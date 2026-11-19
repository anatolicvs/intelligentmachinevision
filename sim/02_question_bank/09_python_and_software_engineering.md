# Production Python and Software Engineering

*Simplified and re-ordered by how often each question is asked (updated 2026-09-10). Question numbers are stable IDs: the interview script's references (e.g. "QB01 Q2") still point to the same questions. The full technical answers, with every source, are preserved in [detailed/09_python_and_software_engineering.md](detailed/09_python_and_software_engineering.md).*

**How interviewers probe this area.** Can you turn research code into something other engineers can run? Typing and packaging show whether you treat interfaces as contracts; testing, profiling, and concurrency show whether you can find a real bottleneck; reproducibility, config, logging, and C++ interop show whether you've operated a training-to-deployment pipeline. Live coding is NumPy-first.

**Legend:** 🔥🔥🔥 asked constantly · 🔥🔥 common · 🔥 deep cut · 🆕 added in the 2026-09-10 update. Answer shape: say the answer in one sentence, explain why, put a number on it, name the trade-off. See [00_most_asked_index.md](00_most_asked_index.md) for the cross-topic study order.

## Study order (most asked first)

| How often | Question | Level |
|---|---|---|
| 🔥🔥 | [Q1. How would you type a function that loads a robot dataset and returns normalized tensors? What do types catch vs runtime checks?](#q1) | Junior |
| 🔥🔥 | [Q2. Other teams need to import your research repo. What would you change to package it for production?](#q2) | Senior |
| 🔥🔥 | [Q3. What's your test pyramid for a data pipeline and a policy training script?](#q3) | Senior |
| 🔥🔥 | [Q4. A Python loop computes mean/std over 100k transitions. How do you speed it up, and when doesn't vectorizing help?](#q4) | Senior |
| 🔥🔥 | [Q5. Your DataLoader loads everything into RAM. How does that change for 10M transitions with multi-camera video?](#q5) | Senior |
| 🔥🔥 | [Q6. A teammate says training is slow. Walk me through finding out why.](#q6) | Senior |
| 🔥🔥 | [Q7. asyncio, threads, or multiprocessing for a robot client that captures camera frames and calls a policy server?](#q7) | Senior |
| 🔥🔥 | [Q8. Why did LeRobot move from one Parquet file per episode to chunked shards? What changes at millions of episodes?](#q8) | Senior |
| 🔥🔥 | [Q9. What's your full reproducibility checklist, and where does it break down?](#q9) | Senior |
| 🔥🔥 | [Q10. Dozens of training configs are growing into unmaintainable argparse. How do you manage config?](#q10) | Senior |
| 🔥🔥 | [Q11. What do you log across collection, training, and deployment so a field failure can be debugged weeks later?](#q11) | Senior |
| 🔥 | [Q12. A 1 kHz control loop is too slow in Python. How do you move it to C++, and what does the Python interface look like?](#q12) | Staff |
| 🔥 | [Q13. You're reviewing a PR that adds a new policy variant, new dataset keys, and a training flag. What do you look for, in order?](#q13) | Senior |

Live coding: see [Live coding](#live-coding) below (16 exercises).

---

## 🔥🔥 Common

*Regularly asked for robot-learning roles; expect several of these.*

<a id="q1"></a>

### Q1. How would you type a function that loads a robot dataset and returns normalized tensors? What do types catch vs runtime checks?

**🔥🔥 Common** · Junior

> [!TIP]
> **30-second answer.** Type the public signature precisely (paths, sequences, return tuple) and use a frozen dataclass for the normalizer so it can't be mutated after it's saved into a checkpoint. Type checkers can't verify array shapes, so assert shapes and dtypes at the loading boundary. Use Pydantic or a validated dataclass for anything crossing serialization (checkpoint schema, configs).

> [!NOTE]
> **Picture it.** Labels on boxes say what's inside; you still open one to check it's not broken.

**Key points**

- `Literal["ee","ee_full","joints"]` turns a typo into a static error.
- Strict mypy/pyright on library modules, not throwaway scripts.
- Frozen = train-time and deploy-time normalization can't silently diverge.

> [!CAUTION]
> **Don't say:** Claiming type hints prevent shape bugs.

---

<a id="q2"></a>

### Q2. Other teams need to import your research repo. What would you change to package it for production?

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** Separate the importable library (no argparse, no side effects on import) from thin CLI scripts. One `pyproject.toml` with a committed lockfile (uv), optional dependency groups (sim, dev), console entry points instead of `python scripts/foo.py`, and datasets/checkpoints kept out of the package. For robotics, also version TensorRT engines per GPU generation.

> [!NOTE]
> **Picture it.** Turning a home kitchen into a restaurant: labeled stations, a fixed menu, and recipes anyone can follow.

**Key points**

- A lockfile pins the whole resolved dependency graph, not just direct pins.
- Editable installs exercise real imports; PYTHONPATH hacks drift.
- Ship compiled bits as per-platform wheels.

> [!CAUTION]
> **Don't say:** An unpinned requirements.txt called "good enough".

---

<a id="q3"></a>

### Q3. What's your test pyramid for a data pipeline and a policy training script?

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** Bottom: exact-value unit tests for pure transforms (action deltas, valid chunk indices). Then property tests (every chunk stays inside its episode), round-trip tests (denormalize(normalize(a)) == a), a fast smoke training run (loss finite and decreasing), and a fixed-seed closed-loop regression in CI. Full statistical evaluation runs nightly, not per merge.

> [!NOTE]
> **Picture it.** Check each ingredient, then the dough, then bake one test cookie, then the full batch.

**Key points**

- Put the deterministic/statistical boundary exactly where randomness enters.
- Use a real tiny headless sim, not a mock: a mock can't catch a sign error.
- Highest-value test: state-key alignment between loader and deployment.

> [!CAUTION]
> **Don't say:** "I watch the loss curve."

---

<a id="q4"></a>

### Q4. A Python loop computes mean/std over 100k transitions. How do you speed it up, and when doesn't vectorizing help?

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** Replace the loop with one NumPy reduction along an axis: it runs in compiled code instead of paying interpreter overhead per element, often 50-200× faster. It won't help with true sequential dependencies (GAE's backward recursion: vectorize across environments instead), tiny arrays, or memory-bandwidth-bound work, where dtype and chunking matter more.

> [!NOTE]
> **Picture it.** Paying for 100k groceries in one transaction instead of 100k separate trips to the register.

**Key points**

- float32 halves bandwidth; accumulate long running stats in float64 or with Welford.
- On GPU, `.item()` in a loop forces a sync every call.
- Profile before rewriting.

> [!CAUTION]
> **Don't say:** "Vectorize everything" without profiling.

---

<a id="q5"></a>

### Q5. Your DataLoader loads everything into RAM. How does that change for 10M transitions with multi-camera video?

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** Stop loading eagerly: use lazy chunked zarr reads or sharded Parquet + MP4 (LeRobot v3). Set num_workers > 0 so video decoding runs in parallel with the GPU, open file handles per worker in worker_init_fn, and use pin_memory and persistent workers. Beyond one machine, stream shards with an IterableDataset and a bounded shuffle buffer.

> [!NOTE]
> **Picture it.** Streaming a movie instead of downloading the whole library first.

**Key points**

- More workers isn't always faster: IPC can cost more than cheap per-sample work.
- Shuffle quality = shard shuffle + buffer size; document it.
- Tune prefetch against measured GPU utilization.

> [!CAUTION]
> **Don't say:** No plan for data outgrowing RAM.

---

<a id="q6"></a>

### Q6. A teammate says training is slow. Walk me through finding out why.

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** Get a baseline (steps/s) and GPU utilization. Low utilization means the bottleneck is upstream: data loading, CPU preprocessing, host-to-device copies. Attach py-spy to see where Python time goes, then cProfile or line_profiler on a short repro. If the GPU is busy but slow, use torch.profiler or nsys for kernel-level detail. Change one thing at a time and re-measure.

> [!NOTE]
> **Picture it.** A doctor takes your temperature before prescribing surgery.

**Key points**

- Usual suspects: num_workers = 0, `.item()` syncs, synchronous checkpoint saves.
- CUDA is async: time with `torch.cuda.synchronize()`.
- py-spy is sampling (low overhead); cProfile instruments everything.

> [!CAUTION]
> **Don't say:** Rewriting the model or adding torch.compile before measuring.

---

<a id="q7"></a>

### Q7. asyncio, threads, or multiprocessing for a robot client that captures camera frames and calls a policy server?

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** The GIL lets only one thread run Python bytecode per process, but I/O releases it. Camera reads, gRPC calls, and disk logging are I/O-bound: use asyncio with queues. CPU-heavy work (video decoding, a 1 kHz filter) goes to a separate process or a C++ extension that releases the GIL. Never pickle across a network-reachable RPC boundary.

> [!NOTE]
> **Picture it.** One chef (the GIL) can juggle many orders waiting on ovens (I/O), but chopping needs more chefs (processes).

**Key points**

- CPU-bound work inside the event loop blocks everything: use `run_in_executor`.
- NumPy/PyTorch kernels release the GIL internally.
- Shared memory for big arrays between processes.

> [!CAUTION]
> **Don't say:** "asyncio speeds up CPU-bound code."

---

<a id="q8"></a>

### Q8. Why did LeRobot move from one Parquet file per episode to chunked shards? What changes at millions of episodes?

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** Millions of small files break filesystems and dataset hubs (listing and per-request overhead), no matter the total size. v3 packs many episodes per Parquet shard and per MP4 file, with a metadata table of offsets so each episode is still addressable. Access pattern should drive file layout; file count is a resource like disk space.

> [!NOTE]
> **Picture it.** A library shelves books in volumes, not one page per shelf.

**Key points**

- Zarr: independently compressed chunks for out-of-core arrays.
- Parquet: column pruning; readers skip whole columns and row groups.
- Memory-map large arrays so only touched chunks are read.

> [!CAUTION]
> **Don't say:** Not knowing that many small files is a real problem on its own.

---

<a id="q9"></a>

### Q9. What's your full reproducibility checklist, and where does it break down?

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** Seed Python, NumPy (preferably an explicit Generator), torch and CUDA, the simulator's own RNG, and each DataLoader worker. Pin library versions with a lockfile. Log git commit, resolved config, and dataset snapshot hash into every checkpoint. It still breaks with multi-GPU reduction order, non-deterministic GPU kernels, and platform BLAS differences. Aim for statistical reproducibility plus full traceability.

> [!NOTE]
> **Picture it.** A lab notebook good enough that a colleague could redo your experiment.

**Key points**

- Deterministic cuDNN only when chasing a specific discrepancy: it's slower.
- hw3's DAgger replay restores the env RNG state: the right pattern.

> [!CAUTION]
> **Don't say:** "`torch.manual_seed(42)` is enough."

---

<a id="q10"></a>

### Q10. Dozens of training configs are growing into unmaintainable argparse. How do you manage config?

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** Use hierarchical, typed config (Hydra, or dataclasses/Pydantic with one TrainConfig). You get validation before an expensive job starts (reject chunk_size = 0), composition (a new experiment is a new YAML file, not a new if-branch), and traceability (the resolved config is saved into the checkpoint with the data hash and commit).

> [!NOTE]
> **Picture it.** A recipe card system instead of sticky notes on the fridge.

**Key points**

- Hydra earns its weight for sweeps; plain dataclasses are fine for small teams.
- Secrets via env vars or a secrets manager, never in YAML.
- A default-construction test catches missing flags (hw3's `--extra-zarr` bug).

> [!CAUTION]
> **Don't say:** No link between config and reproducibility.

---

<a id="q11"></a>

### Q11. What do you log across collection, training, and deployment so a field failure can be debugged weeks later?

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** Three levels, one ID scheme. Episodes: id and source (teleop, DAgger takeover). Steps: who was in control, which chunk and timestep produced each action. Training: structured JSON logs with run id, dataset hash, loss parts, gradient norm, a periodic mini-eval. Deployment: per-episode records tagged with the registry policy id, latency histograms, safety-filter activations, peak force.

> [!NOTE]
> **Picture it.** A package tracking number that works from the warehouse to your doorstep.

**Key points**

- High-rate sensor streams go to MCAP, not the logger.
- Structured logging (structlog, JSON), not print.
- Chain: episode → dataset snapshot → registry entry → deployed policy → field telemetry.

> [!CAUTION]
> **Don't say:** Free-text prints with no linking IDs.

---

## 🔥 Deep cut

*Role-specific or senior/staff depth. Rarer, but it's what separates strong candidates.*

<a id="q12"></a>

### Q12. A 1 kHz control loop is too slow in Python. How do you move it to C++, and what does the Python interface look like?

**🔥 Deep cut** · Staff

> [!TIP]
> **30-second answer.** First confirm by profiling that it's interpreter overhead. Write the hot core as a small C++ class exposed with pybind11 or nanobind, take NumPy arrays zero-copy (`py::array_t` with c_style | forcecast), release the GIL during the C++ work, build with scikit-build-core into a wheel, and pin the compiler/ABI. Keep training, config, and orchestration in Python.

> [!NOTE]
> **Picture it.** Moving only the engine to the race car, not the whole garage.

**Key points**

- nanobind: smaller binaries, faster builds; pybind11: broader compatibility.
- Test against a NumPy reference on fixed inputs.
- torch C++ extensions only for ops that need autograd.

> [!CAUTION]
> **Don't say:** Rewriting the whole pipeline in C++.

---

<a id="q13"></a>

### Q13. You're reviewing a PR that adds a new policy variant, new dataset keys, and a training flag. What do you look for, in order?

**🔥 Deep cut** · Senior

> [!TIP]
> **30-second answer.** Order by cost to fix later. 1) Numerically load-bearing code: does the new action delta match the existing convention (sign, order, frame)? 2) Cross-stage contracts: is the new state key sliced identically in training and deployment; do old checkpoints still load? 3) Unseeded randomness. 4) Tests with hand-checkable values. 5) How it was evaluated (paired, fixed seeds). Style last.

> [!NOTE]
> **Picture it.** Check the foundation and wiring before the paint color.

**Key points**

- Silent label bugs are the most expensive category.
- Block on missing tests for label or normalization changes; follow-up tickets for low-risk additions.
- Ask: what does this change assume is true elsewhere?

> [!CAUTION]
> **Don't say:** Reviewing only style.

---

<a id="live-coding"></a>

## Live coding

NumPy/PyTorch exercises with short reference solutions. LC1-LC10 are the originals; LC11-LC16 are the tasks most often reported in real loops (Skild AI, Waymo, Apple, Tesla, Meta, top-10 ML lists).

| How often | Question | Level |
|---|---|---|
| 🔥🔥🔥 | [LC11. Compute discounted returns for a reward sequence in one reverse pass, O(n).](#lc11) | Junior |
| 🔥🔥🔥 | [LC12. Implement batch normalization (forward, train and eval mode) in NumPy.](#lc12) | Junior |
| 🔥🔥🔥 | [LC13. Implement a vectorized 2D convolution in NumPy, and count its parameters.](#lc13) | Senior |
| 🔥🔥🔥 | [LC14. Implement scaled dot-product attention, with the backward pass.](#lc14) | Senior |
| 🔥🔥🔥 | [LC15. Implement IoU and non-maximum suppression for boxes [x1, y1, x2, y2].](#lc15) | Junior |
| 🔥🔥🔥 | [LC16. Implement k-means clustering.](#lc16) | Junior |
| 🔥🔥 | [LC1. Given cumulative episode_ends and chunk size H, return every valid chunk start that stays inside one episode.](#lc1) | Senior |
| 🔥🔥 | [LC2. Implement a fixed-capacity ring buffer: O(1) push, read the last k in order.](#lc2) | Junior |
| 🔥🔥 | [LC3. Compute the relative rotation between two quaternions (w, x, y, z).](#lc3) | Senior |
| 🔥🔥 | [LC4. Compute GAE for (T, num_envs) arrays, vectorized over environments.](#lc4) | Senior |
| 🔥🔥 | [LC5. 10M transitions don't fit in RAM. Compute a running mean and std in one pass, numerically stable.](#lc5) | Senior |
| 🔥🔥 | [LC7. Sanitize a raw policy action: NaN check, joint-limit clamp, and a per-step rate limit.](#lc7) | Senior |
| 🔥🔥 | [LC8. Vectorized Wilson 95% confidence intervals for many tasks at once.](#lc8) | Junior |
| 🔥 | [LC6. Blend the last K predicted chunks for the current timestep with ACT-style weights w_i = exp(−m·i).](#lc6) | Senior |
| 🔥 | [LC9. Greedy farthest-point coreset: pick k embeddings that maximize the minimum distance to the chosen set.](#lc9) | Senior |
| 🔥 | [LC10. Sketch an asyncio producer (camera) and consumer (inference) with backpressure.](#lc10) | Senior |

## Live coding: 🔥🔥🔥 Asked constantly

*Shows up in most robotics/ML loops or was reported verbatim at robot-learning companies.*

<a id="lc11"></a>

### LC11. Compute discounted returns for a reward sequence in one reverse pass, O(n).

**🔥🔥🔥 Asked constantly** · Junior · Reported: Skild AI · 🆕 added 2026-09-10

> [!TIP]
> **30-second answer.** Walk backward keeping a running return: G_t = r_t + γ·G_{t+1}. Reset at episode ends so returns don't leak across episodes.

**Key points**

- O(n) time, O(n) output.
- The same backward pattern gives GAE.
- Common bug: forgetting the done reset.

**Solution**

```python
import numpy as np

def discounted_returns(rewards, gamma, dones=None):
    rewards = np.asarray(rewards, dtype=np.float64)
    dones = np.zeros_like(rewards) if dones is None else np.asarray(dones, dtype=np.float64)
    out = np.empty_like(rewards)
    running = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        running = rewards[t] + gamma * running * (1.0 - dones[t])
        out[t] = running
    return out

# discounted_returns([1, 1, 1], 0.5) -> [1.75, 1.5, 1.0]
```

> [!CAUTION]
> **Don't say:** An O(n²) double loop, or returns leaking across episode boundaries.

---

<a id="lc12"></a>

### LC12. Implement batch normalization (forward, train and eval mode) in NumPy.

**🔥🔥🔥 Asked constantly** · Junior · Reported: Waymo · Apple · 🆕 added 2026-09-10

> [!TIP]
> **30-second answer.** In training, normalize with the batch mean and variance and update running averages. In eval, use the running averages. Then scale and shift with learned γ and β.

**Key points**

- Normalize per feature: axis 0 for (N, D); axes (0, 2, 3) for (N, C, H, W).
- eps inside the sqrt.
- PyTorch's running variance uses the unbiased estimate; mention it.

**Solution**

```python
import numpy as np

def batchnorm_forward(x, gamma, beta, run_mean, run_var,
                      training=True, momentum=0.1, eps=1e-5):
    if training:
        mu, var = x.mean(axis=0), x.var(axis=0)
        run_mean[:] = (1 - momentum) * run_mean + momentum * mu
        run_var[:]  = (1 - momentum) * run_var  + momentum * var
    else:
        mu, var = run_mean, run_var
    x_hat = (x - mu) / np.sqrt(var + eps)
    return gamma * x_hat + beta
```

> [!CAUTION]
> **Don't say:** Using batch statistics at eval time.

---

<a id="lc13"></a>

### LC13. Implement a vectorized 2D convolution in NumPy, and count its parameters.

**🔥🔥🔥 Asked constantly** · Senior · Reported: Tesla · Meta · 🆕 added 2026-09-10

> [!TIP]
> **30-second answer.** Pad, build a strided view of every K×K patch (im2col without copying), then contract channels and kernel dimensions with the filters in one einsum. Parameters: F·C·KH·KW weights + F biases.

**Key points**

- Output: (H + 2P − K)//S + 1.
- Naive version: 6 nested loops. Say that first, then vectorize.
- Deep-learning "convolution" is actually cross-correlation (no kernel flip).

**Solution**

```python
import numpy as np
from numpy.lib.stride_tricks import as_strided

def conv2d(x, w, b, stride=1, pad=0):
    # x: (N, C, H, W)   w: (F, C, KH, KW)   b: (F,)
    N, C, H, W = x.shape
    F, _, KH, KW = w.shape
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    Ho = (H + 2 * pad - KH) // stride + 1
    Wo = (W + 2 * pad - KW) // stride + 1
    s0, s1, s2, s3 = xp.strides
    patches = as_strided(xp, shape=(N, C, Ho, Wo, KH, KW),
                         strides=(s0, s1, s2 * stride, s3 * stride, s2, s3))
    return np.einsum("nchwij,fcij->nfhw", patches, w) + b[None, :, None, None]

# params = F*C*KH*KW + F
```

> [!CAUTION]
> **Don't say:** Getting the output size or parameter count wrong.

---

<a id="lc14"></a>

### LC14. Implement scaled dot-product attention, with the backward pass.

**🔥🔥🔥 Asked constantly** · Senior · Reported: Tesla · 🆕 added 2026-09-10

> [!TIP]
> **30-second answer.** Scores = QKᵀ/√d, row-wise softmax (subtract the max for stability), multiply by V. Backward: dV = Aᵀ·dO; dA = dO·Vᵀ; softmax backward dS = A ⊙ (dA − rowsum(dA ⊙ A)); then dQ = dS·K/√d and dK = dSᵀ·Q/√d.

**Key points**

- Masking: set masked scores to −inf (or −1e9) before softmax.
- Cost O(n²·d) time and O(n²) memory for the attention matrix.
- Check gradients numerically with finite differences.

**Solution**

```python
import numpy as np

def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)

def attention(Q, K, V, mask=None):
    d = Q.shape[-1]
    S = Q @ K.swapaxes(-1, -2) / np.sqrt(d)
    if mask is not None:
        S = np.where(mask, S, -1e9)
    A = softmax(S)
    return A @ V, A

def attention_backward(dO, Q, K, V, A):
    d = Q.shape[-1]
    dV = A.swapaxes(-1, -2) @ dO
    dA = dO @ V.swapaxes(-1, -2)
    dS = A * (dA - (dA * A).sum(axis=-1, keepdims=True))
    dQ = dS @ K / np.sqrt(d)
    dK = dS.swapaxes(-1, -2) @ Q / np.sqrt(d)
    return dQ, dK, dV
```

> [!CAUTION]
> **Don't say:** Forgetting the max-subtraction or the √d scaling.

---

<a id="lc15"></a>

### LC15. Implement IoU and non-maximum suppression for boxes [x1, y1, x2, y2].

**🔥🔥🔥 Asked constantly** · Junior · Reported: CV FAQ lists · 🆕 added 2026-09-10

> [!TIP]
> **30-second answer.** IoU: clip the intersection width and height at zero, divide by the sum of areas minus the intersection. NMS: sort by score, keep the best, drop every remaining box with IoU above the threshold, repeat.

**Key points**

- O(n²) worst case; fine for hundreds of boxes.
- Run per class (or offset boxes by class id).
- Add a tiny eps to avoid dividing by zero on empty boxes.

**Solution**

```python
import numpy as np

def iou(box, boxes):
    x1 = np.maximum(box[0], boxes[:, 0]); y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2]); y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return inter / (area(box) + area(boxes) - inter + 1e-9)

def nms(boxes, scores, thr=0.5):
    order = np.argsort(scores)[::-1]
    keep = []
    while order.size:
        i, rest = order[0], order[1:]
        keep.append(int(i))
        order = rest[iou(boxes[i], boxes[rest]) <= thr]
    return keep
```

> [!CAUTION]
> **Don't say:** Negative intersections when boxes don't overlap (forgetting to clip).

---

<a id="lc16"></a>

### LC16. Implement k-means clustering.

**🔥🔥🔥 Asked constantly** · Junior · Reported: Top-10 ML question · 🆕 added 2026-09-10

> [!TIP]
> **30-second answer.** Pick k starting centers, then alternate: assign each point to its nearest center, move each center to the mean of its points. Stop when centers stop moving. Use k-means++ seeding for better starts; handle empty clusters.

**Key points**

- Each iteration O(N·k·D).
- Converges to a local minimum: run several seeds.
- Choose k with the elbow method or silhouette score.

**Solution**

```python
import numpy as np

def kmeans(X, k, iters=100, seed=0):
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), k, replace=False)]
    for _ in range(iters):
        d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(-1)   # (N, k)
        labels = d.argmin(axis=1)
        new_C = np.array([X[labels == j].mean(0) if np.any(labels == j) else C[j]
                          for j in range(k)])
        if np.allclose(new_C, C):
            break
        C = new_C
    return C, labels
```

> [!CAUTION]
> **Don't say:** No handling of empty clusters or convergence.

---

## Live coding: 🔥🔥 Common

*Regularly asked for robot-learning roles; expect several of these.*

<a id="lc1"></a>

### LC1. Given cumulative episode_ends and chunk size H, return every valid chunk start that stays inside one episode.

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** For each episode [start, end), starts run from start to end − H. Episodes shorter than H contribute nothing. Each episode of length L gives max(0, L − H + 1) samples.

**Key points**

- This is hw3's `build_valid_indices`.
- Test: ends [5, 8, 30], H = 4 → [0, 1, 8 … 26]; the length-3 episode is dropped.

**Solution**

```python
import numpy as np

def build_valid_indices(episode_ends, H):
    starts = np.concatenate(([0], episode_ends[:-1]))
    valid = [np.arange(s, e - H + 1) for s, e in zip(starts, episode_ends) if e - s >= H]
    return np.concatenate(valid) if valid else np.empty(0, dtype=np.int64)
```

> [!CAUTION]
> **Don't say:** Off-by-one at the episode end.

---

<a id="lc2"></a>

### LC2. Implement a fixed-capacity ring buffer: O(1) push, read the last k in order.

**🔥🔥 Common** · Junior · Reported: RL engineer lists

> [!TIP]
> **30-second answer.** Preallocate an array, keep a write pointer and a size. Push writes at the pointer and wraps with modulo. Read the last k with modular indexing instead of shifting data.

**Key points**

- No reallocation, no Python list growth.
- A replay buffer is the same idea plus random sampling.

**Solution**

```python
import numpy as np

class RingBuffer:
    def __init__(self, capacity, dim, dtype=np.float32):
        self.buf = np.zeros((capacity, dim), dtype=dtype)
        self.cap, self.ptr, self.size = capacity, 0, 0

    def push(self, x):
        self.buf[self.ptr] = x
        self.ptr = (self.ptr + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def last(self, k):
        k = min(k, self.size)
        return self.buf[(self.ptr - np.arange(k, 0, -1)) % self.cap]
```

> [!CAUTION]
> **Don't say:** Shifting the whole array on every push.

---

<a id="lc3"></a>

### LC3. Compute the relative rotation between two quaternions (w, x, y, z).

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** Normalize both, compute q_rel = q_{t+1} ⊗ conj(q_t) with the Hamilton product, and normalize the result. q and −q are the same rotation; pick w ≥ 0 for consistency.

**Key points**

- Order matters: quaternion multiplication doesn't commute.
- Matches hw3's `_ee_full_delta`.

**Solution**

```python
import numpy as np

def qnorm(q):  return q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-8)
def qconj(q):  return q * np.array([1, -1, -1, -1])

def qmul(a, b):
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack([w1*w2 - x1*x2 - y1*y2 - z1*z2,
                     w1*x2 + x1*w2 + y1*z2 - z1*y2,
                     w1*y2 - x1*z2 + y1*w2 + z1*x2,
                     w1*z2 + x1*y2 - y1*x2 + z1*w2], axis=-1)

def relative_rotation(q_t, q_t1):
    return qnorm(qmul(qnorm(q_t1), qconj(qnorm(q_t))))
```

> [!CAUTION]
> **Don't say:** Subtracting Euler angles.

---

<a id="lc4"></a>

### LC4. Compute GAE for (T, num_envs) arrays, vectorized over environments.

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** Keep the time loop (each step depends on the next), but do all environments at once inside it: δ = r + γ·V_next·(1 − done) − V, then A = δ + γλ·(1 − done)·A_next.

**Key points**

- Never a nested Python loop over environments.
- Matches hw4's `buffers.py`.

**Solution**

```python
import numpy as np

def compute_gae(rewards, values, dones, last_val, gamma, lam):
    T, E = rewards.shape
    adv = np.zeros((T, E), dtype=np.float32)
    next_adv, next_val = np.zeros(E, dtype=np.float32), last_val
    for t in reversed(range(T)):
        nd = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_val * nd - values[t]
        next_adv = delta + gamma * lam * next_adv * nd
        adv[t], next_val = next_adv, values[t]
    return adv
```

> [!CAUTION]
> **Don't say:** Trying to vectorize over time.

---

<a id="lc5"></a>

### LC5. 10M transitions don't fit in RAM. Compute a running mean and std in one pass, numerically stable.

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** Welford's algorithm: update the mean with each new value, and accumulate squared deviations using both the old and new mean. Memory stays O(dim), and it avoids the cancellation of E[x²] − E[x]².

**Key points**

- Accumulate in float64.
- Batched/parallel version: Chan's merge formula.

**Solution**

```python
import numpy as np

class Welford:
    def __init__(self, dim):
        self.n, self.mean, self.m2 = 0, np.zeros(dim), np.zeros(dim)

    def update(self, batch):
        for x in batch:
            self.n += 1
            d = x - self.mean
            self.mean += d / self.n
            self.m2 += d * (x - self.mean)

    @property
    def std(self):
        return np.sqrt(self.m2 / max(self.n - 1, 1))
```

> [!CAUTION]
> **Don't say:** Computing E[x²] − E[x]² in float32.

---

<a id="lc7"></a>

### LC7. Sanitize a raw policy action: NaN check, joint-limit clamp, and a per-step rate limit.

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** If anything is non-finite, hold the previous action. Clamp to joint limits first, then limit the change from the previous action. That order keeps the command inside limits and moving at a safe rate.

**Key points**

- Layer 1 of the safety stack, before any CBF filter.
- A NaN must never reach hardware.

**Solution**

```python
import numpy as np

def sanitize(raw, prev, low, high, max_rate):
    if not np.all(np.isfinite(raw)):
        return prev.copy()
    clamped = np.clip(raw, low, high)
    return prev + np.clip(clamped - prev, -max_rate, max_rate)
```

> [!CAUTION]
> **Don't say:** Letting a NaN through, or no rate limit.

---

<a id="lc8"></a>

### LC8. Vectorized Wilson 95% confidence intervals for many tasks at once.

**🔥🔥 Common** · Junior

> [!TIP]
> **30-second answer.** Apply the Wilson formula elementwise on arrays of successes k and trials n.

**Key points**

- wilson_ci([16, 40], [20, 50]) → lower [0.58, 0.67], upper [0.92, 0.89].
- This is the per-task gate a nightly eval job runs.

**Solution**

```python
import numpy as np

def wilson_ci(k, n, z=1.96):
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return center - half, center + half
```

> [!CAUTION]
> **Don't say:** Using the Wald formula.

---

## Live coding: 🔥 Deep cut

*Role-specific or senior/staff depth. Rarer, but it's what separates strong candidates.*

<a id="lc6"></a>

### LC6. Blend the last K predicted chunks for the current timestep with ACT-style weights w_i = exp(−m·i).

**🔥 Deep cut** · Senior

> [!TIP]
> **30-second answer.** Stack the K candidate actions for this timestep (i = 0 oldest), build the exponential weights, normalize, and take the weighted sum.

**Key points**

- Larger m trusts the oldest prediction more; smaller m blends evenly.
- Costs K× inference; can average across modes at high latency.

**Solution**

```python
import numpy as np

def temporal_ensemble(candidates, m=0.01):
    w = np.exp(-m * np.arange(len(candidates)))
    w /= w.sum()
    return (w[:, None] * candidates).sum(axis=0)
```

> [!CAUTION]
> **Don't say:** Forgetting to normalize the weights.

---

<a id="lc9"></a>

### LC9. Greedy farthest-point coreset: pick k embeddings that maximize the minimum distance to the chosen set.

**🔥 Deep cut** · Senior

> [!TIP]
> **30-second answer.** Start from a random point. Keep each point's distance to its nearest chosen point; after each pick, update with the new point's distances and choose the argmax. O(N·k) instead of an O(N²) distance matrix.

**Key points**

- k-center greedy is a 2-approximation.
- Visual embeddings can drop rare actions; consider state-action embeddings.

**Solution**

```python
import numpy as np

def farthest_point_coreset(X, k, seed=0):
    rng = np.random.default_rng(seed)
    chosen = [int(rng.integers(len(X)))]
    min_d = np.full(len(X), np.inf)
    for _ in range(k - 1):
        min_d = np.minimum(min_d, np.linalg.norm(X - X[chosen[-1]], axis=1))
        chosen.append(int(np.argmax(min_d)))
    return np.array(chosen)
```

> [!CAUTION]
> **Don't say:** Building the full N×N matrix.

---

<a id="lc10"></a>

### LC10. Sketch an asyncio producer (camera) and consumer (inference) with backpressure.

**🔥 Deep cut** · Senior

> [!TIP]
> **30-second answer.** Link them with a bounded asyncio.Queue. When inference is slow, the queue fills and `put` blocks the camera coroutine: that's backpressure. An unbounded queue just hides the slowness until memory runs out.

**Key points**

- maxsize = how many frames you tolerate in flight (latency budget).
- Use a sentinel (None) to stop the consumer.

**Solution**

```python
import asyncio

async def capture(queue, n):
    for i in range(n):
        await queue.put(await get_frame(i))   # blocks when full
    await queue.put(None)

async def infer(queue):
    while (frame := await queue.get()) is not None:
        await apply_action(await run_policy(frame))

async def main(n):
    q = asyncio.Queue(maxsize=4)
    await asyncio.gather(capture(q, n), infer(q))
```

> [!CAUTION]
> **Don't say:** An unbounded queue.

---

## 60-Second Cheat Sheet

1. **Wilson CI**, not Wald: `center=(p̂+z²/2n)/(1+z²/n) ± half`. At n=50, 80% success has a
   67-89% 95% CI — a 10-point gap at n=50 is not statistically separable.
2. **GAE**: `δ_t = r_t + γ·V(s_{t+1})·(1-done) − V(s_t)`; `A_t = δ_t + γλ·A_{t+1}·(1-done)` —
   backward-in-time recurrence, vectorize over the env/batch dimension, keep the time loop.
3. **GIL**: one thread executes Python bytecode at a time per process; `asyncio`/threads for
   I/O-bound work, `multiprocessing`/C++ extensions for CPU-bound pure-Python work.
4. **Never pickle across a network-reachable RPC boundary** — real CVE (CVE-2026-25874) in
   LeRobot's async gRPC path from exactly this.
5. **`build_valid_indices`**: a chunk window of size H contributes `L−H+1` samples per episode of
   length L; episodes with `L<H` are silently dropped.
6. **Reproducibility checklist**: seed Python/NumPy/torch/CUDA + the simulator's own RNG +
   DataLoader worker seeds; log git commit + resolved config + dataset snapshot hash into every
   checkpoint; bit-exact cross-GPU-generation reproducibility is not realistic.
7. **Test pyramid**: exact-value unit tests → property tests → tolerance/round-trip tests → fast
   NaN/loss-decreasing smoke test → fixed-seed behavioral regression → nightly full statistical
   eval with a CI gate.
8. **LeRobot v3 vs v2**: chunked Parquet + concatenated per-camera MP4 replaces one-file-per-episode,
   because millions of small files break filesystems/hubs regardless of total bytes.
9. **Canary rollout**: 1% → 5% → 25-50% → 100%, auto-rollback on p99 latency +20%, error rate
   +1pt, or eval-score drop >5%; rollback is a registry-alias change, never a redeploy.
10. **Safety layering is independent of the policy**: NaN/clamp/rate-limit → CBF-QP filter →
    force-torque threshold → heartbeat watchdog with fallback safe-stop → hardware E-stop the
    software never touches — the policy is never the last line of defense.

---

## Sources

- https://arxiv.org/abs/2409.09491 (Kress-Gazit et al., evaluation statistics)
- https://arxiv.org/abs/2503.10966 (STEP sequential testing)
- https://arxiv.org/abs/2506.18123 (RoboArena, pairwise ranking)
- https://www.roboticsproceedings.org/rss19/p016.pdf (ACT temporal ensembling, `w_i = exp(-m i)`)
- https://www.pi.website/research/real_time_chunking and https://arxiv.org/html/2506.07339 (Real-Time Chunking)
- https://huggingface.co/docs/lerobot/en/async and https://huggingface.co/blog/async-robot-inference (LeRobot async gRPC)
- https://github.com/huggingface/lerobot/issues/3047 (pickle-over-gRPC RCE, CVE-2026-25874)
- https://huggingface.co/blog/lerobot-datasets-v3 (LeRobotDataset v3)
- https://foxglove.dev/robotics/rviz-vs-foxglove-vs-rerun and https://www.trossenrobotics.com/post/robotics-data-pipeline-tools-mcap-vs-lerobot-vs-openpi (MCAP)
- https://docs.ray.io/en/latest/data/data.html (Ray Data)
- https://mlai.qa/blog/prefect-vs-metaflow-vs-flyte-vs-airflow-mlops-2026/ (orchestration)
- https://www.kdnuggets.com/python-project-setup-2026-uv-ruff-ty-polars (production Python tooling)
- https://mlflow.org/articles/what-is-canary-deployment-ai (canary rollout)
- https://arxiv.org/abs/2607.14488 (CBF-QP safety filter)
- https://arxiv.org/html/2603.22703 (safe-stoppability envelopes)
- https://www.jetson-ai-lab.com/tutorials/openpi_on_thor/ and https://nvidia-isaac-gr00t.mintlify.app/deployment/tensorrt (export/deployment, TRT ABI constraints)
- Local: `imitation_learning/hw3/dataset.py`, `model.py`, `eval_utils.py`, `teleop_utils.py`,
  `scripts/compute_actions.py`, `scripts/train.py`, `scripts/dagger_eval.py` (read directly for
  this note; see also `sim/research_notes/repo_hw3_imitation_learning.md`)
- Local: `reinforcement_learning/rl/buffers.py` (GAE recurrence, read directly for LC4)
- `sim/research_notes/07_evaluation_deployment_mlops.md` (statistics, deployment latency budgets,
  MLOps canary/registry, data infrastructure, production-Python expectations)

All MLOps tooling numbers and the CVE identifier are as reported in
`07_evaluation_deployment_mlops.md`; anything not traceable to that note or to code read directly
in this repository (Welford's algorithm, GIL semantics, general asyncio/pybind11 mechanics) is
standard computer-science background, not a claim about Agile Robots' internal engineering stack.
