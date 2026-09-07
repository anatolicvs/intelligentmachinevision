# Production Python and Software Engineering for ML/Robotics Pipelines

Interviewers probe this area to see whether a candidate can turn research code into a system
other engineers can operate: typing/packaging show whether interfaces are treated as contracts;
testing shows whether data pipelines and policies are verified like normal software, not just
"the loss went down"; numpy/torch performance and profiling show whether a candidate can find and
fix a real bottleneck instead of guessing; concurrency and streaming show understanding of the
GIL, backpressure, and why a multi-terabyte dataset can't be loaded into RAM; reproducibility,
config, logging, and C++ interop show whether the candidate has actually operated a
training-to-deployment pipeline under someone else's SLA. The strongest signal at senior/staff
level is systems thinking: does a choice at one layer (chunk indexing, config validation, RPC
serialization) create a failure mode two layers away? Questions below are anchored in this
repo's own code (`hw3_imitation_learning`, `hw4_reinforcement_learning`) and the
evaluation/deployment/MLOps research note wherever possible.

---

## Question 1 — Typing and dataclasses for a data pipeline

**Question:** "How would you type a function that loads a robot-arm dataset from zarr and
returns normalized state/action tensors? What do you enforce with types versus runtime checks?"

**What is being probed:** Whether the candidate knows what a static type checker can verify
versus what only a runtime assertion catches.

**Strong answer:** `hw3/dataset.py` already shows the right pattern: a frozen dataclass
`Normalizer` (`state_mean`, `state_std`, `action_mean`, `action_std` as `np.ndarray`) with a
`from_data` classmethod. Frozen is correct — the normalizer is serialized into the checkpoint and
must never mutate, since train-time and deploy-time denormalization must agree bit-for-bit. I'd
type public functions precisely, e.g. `load_zarr(path: Path, state_keys: Sequence[str] | None =
None) -> tuple[np.ndarray, np.ndarray, np.ndarray]` with shapes in the docstring, since shape
correctness is exactly what mypy/pyright cannot check — that's a runtime assertion's job, placed
at the load boundary so a bug surfaces there, not three frames later inside a broadcasting error.
For anything crossing a serialization boundary (the checkpoint dict with `model_state_dict`,
`normalizer`, `chunk_size`, `policy_type`, `state_keys`, `action_keys`) I'd use Pydantic or a
validated dataclass instead of a bare dict, so a renamed field fails loudly at load time instead
of breaking `eval_utils.load_checkpoint` on someone else's machine days later. I'd run strict
mypy/pyright on library modules (`hw3/dataset.py`, `model.py`, `eval_utils.py`), not on one-off
scripts.

**Follow-ups:**
- *Type NumPy shapes/dtypes?* jaxtyping/`NDArray[np.float32]` cover dtype; shape typing isn't
  reliably checked today (unverified for current tooling) — still rely on runtime asserts.
- *Dataclass vs Pydantic?* Dataclasses for internal value objects (`Normalizer`); Pydantic at
  config boundaries where you parse and validate from YAML/JSON.
- *Why `frozen=True`?* Prevents in-place mutation of a checkpoint's normalizer during debugging
  from silently desyncing train/eval.

**Red flags:** Claiming type hints alone prevent shape bugs; `Any`/bare `dict` for checkpoint
schemas "for flexibility."

**Teach yourself:** Type hints are static-only by default — `def f(x: int)` accepts a string at
runtime. Use `TypedDict`/`Protocol`/`Literal` for structural contracts (e.g.
`Literal["ee","ee_full","joints"]` turns an invalid action-space string into a static error
instead of a runtime `KeyError`, exactly the class of bug `select_action_space` in
`compute_actions.py` is exposed to). Runtime validation is the independent second line of defense
for shapes, ranges, and invariants types can't express.

**Difficulty:** junior/senior.

---

## Question 2 — Packaging a research repo for production

**Question:** "`hw3_imitation_learning` has `hw3/`, `scripts/`, `student_eval/`, and a compiled
`eval_harness`. If other teams had to import this, what would you change?"

**What is being probed:** Separating library from scripts, dependency pinning, and awareness that
robotics stacks also pin CUDA/TRT ABI, not just Python packages.

**Strong answer:** Draw a hard boundary between `hw3/` (importable library — zero argparse, zero
side effects on import) and `scripts/` (thin CLIs). Add a `pyproject.toml` as the single source of
truth with a committed lockfile (uv per the notes' 2026 tooling survey), and split optional
dependency groups (`sim` for mujoco, `dev` for pytest/ruff/mypy, `student` for the platform-specific
compiled `eval_harness`, gated behind an explicit platform check rather than a bare import).
Console-script entry points replace `python scripts/foo.py` so behavior is identical whether
installed editable or as a wheel in CI. Keep `datasets/` and `checkpoints/` entirely out of the
package — those are versioned runtime artifacts (dataset snapshot hash, model registry), not code.
For the robotics-specific pain, per the deployment note: TensorRT engines are tied to a specific
GPU architecture *and* TRT version, so pinning the Python wheel isn't enough — the build matrix
needs one engine artifact per Jetson generation, documented alongside the package.

**Follow-ups:**
- *Why `pip install -e .` over `PYTHONPATH` hacks?* Editable installs exercise real dependency
  resolution and entry points; raw path hacks silently diverge across dev machines.
- *Compiled artifact like `eval_harness.so`?* Ship as platform-classified package data or a
  separate per-platform wheel, not runtime `platform.system()` branching.
- *uv vs poetry?* Either; the material point is a committed lockfile for reproducible resolution.

**Red flags:** Unpinned `requirements.txt` treated as sufficient; no library/script separation.

**Teach yourself:** `pyproject.toml` (PEP 621) is the single metadata/dependency/build-backend
file. A lockfile pins the exact resolved dependency graph (versions and hashes), which is what
makes a build reproducible months later — direct pins alone don't. Editable installs symlink the
package so source edits are picked up while still exercising real import machinery.

**Difficulty:** senior.

---

## Question 3 — Testing strategy for a data pipeline and a policy

**Question:** "What's your test pyramid for `compute_actions.py` and `train.py`, from unit tests
up to full training runs?"

**What is being probed:** A layered strategy for stochastic numerical ML code, not just "I write
pytest tests."

**Strong answer:** Bottom: exact-value unit tests for pure transforms. `compute_actions_for_episodes`
has a crisp contract (`a_t = s_{t+1}-s_t`, episodes with `L<2` dropped, `keep_idx` aligns
auxiliary arrays) — test with a synthetic `[5,1,4]`-length episode array and assert the length-1
episode vanishes. `build_valid_indices([5,8,30], H=4) -> [0,1,8,...,26]` is a golden-value test
with no randomness. Next: property tests (Hypothesis) for invariants — every returned chunk start
satisfies `i+H <= episode_end`, and the count equals `sum(max(0, L-H+1))`. Next: round-trip
tests — `denormalize(normalize(a)) == a`, and the `Normalizer`'s `1e-6` std floor actually prevents
divide-by-zero on a constant feature. Next: a fast deterministic mini-training smoke test (tiny
synthetic dataset, 50 steps, assert finite and decreasing loss) that catches NaNs/shape mismatches
in `ObstaclePolicy`/`MultiTaskPolicy` in seconds, on every PR. Top: fixed-seed behavioral
regression — 10-20 sim episodes checked into CI, failing if success rate on a frozen checkpoint
drops, since a bug in `apply_action`/`obs_to_state` only shows up in closed-loop rollout, not a
unit test. Full 100-episode statistical eval with a Wilson-CI regression gate is a nightly job, not
a merge gate — too slow for CI.

**Follow-ups:**
- *Testing stochastic DAgger recording?* Seed the env's RNG, assert exact behavior for
  deterministic parts, statistical bounds only where randomness is genuine.
- *Highest-value single test here?* Shape/index alignment across `state_ee_full` renaming and
  `keep_idx` trimming — the note flags a real 6-dim-vs-5-dim `state_joints` footgun there.
- *Mock MuJoCo?* No — for eval-loop tests use the real tiny headless sim with a fixed seed; a mock
  can't catch a wrong sign convention in `apply_action`.

**Red flags:** "I just watch the loss curve"; no boundary between deterministic and statistical
tests.

**Teach yourself:** ML pipeline test pyramids have more layers than typical software: exact unit
tests → property tests → tolerance/round-trip tests → fast NaN/loss-decreasing smoke tests →
fixed-seed behavioral regression → scheduled full statistical eval with a CI gate. Put the
deterministic/statistical boundary exactly where randomness genuinely enters.

**Difficulty:** senior.

---

## Question 4 — NumPy/PyTorch vectorization

**Question:** "A Python `for` loop computes per-dimension mean/std over 100k transitions. How do
you speed it up, and when does vectorizing *not* help?"

**What is being probed:** Concrete vectorization intuition and its limits (memory bandwidth,
sequential recurrences).

**Strong answer:** `Normalizer.from_data` already does this right — `states.mean(axis=0)` over
the whole `(N,S)` array in one call instead of a Python accumulation loop. A vectorized NumPy
reduction dispatches once into compiled C/BLAS instead of paying CPython's per-iteration overhead
N times — easily 50-200x for a reduction like this. General pattern: broadcasting instead of
nested loops, `np.where` instead of per-element branching, `np.cumsum`/`reduceat` where the
recurrence allows. Vectorization stops helping in three cases: (1) genuine sequential
dependency — GAE's backward recurrence in `hw4/rl/buffers.py` (`advantage_t` depends on
`advantage_{t+1}`) can't collapse into one reduction, though you can still vectorize across the
parallel-env dimension (Live-Coding Q4); (2) arrays small enough that Python overhead is
negligible; (3) memory-bandwidth-bound work, where the array doesn't fit in cache and no amount of
"more vectorized" beats the hardware limit — dtype (float32 halves bandwidth vs float64) and
chunking matter more there. On GPU, never call `.item()`/index a CUDA tensor inside a Python loop:
each call forces a device-to-host sync, serializing what should be async kernel launches.

**Follow-ups:**
- *GAE loop concretely?* Vectorize across the batch/env dimension per timestep; keep only the time
  axis sequential (Live-Coding Q4).
- *float32 vs float64?* Training tensors stay float32; a running normalization stat accumulated
  over millions of samples in float32 can lose precision — use a float64 accumulator or Welford's
  algorithm (Live-Coding Q5).
- *How do you know it's overhead-bound vs bandwidth-bound?* Profile; if wall time tracks the
  memory-bandwidth bound, restructuring the loop won't help further.

**Red flags:** "Just numba/vectorize everything" without profiling first; unaware of GPU sync
cost from `.item()` in a hot loop.

**Teach yourself:** Vectorized ops dispatch once into SIMD/cache-aware compiled code instead of N
interpreter round-trips. Broadcasting combines shapes like `(N,1)` and `(1,M)` without explicit
loops. Once you're bandwidth- or compute-bound at the kernel level, no further vectorization
helps — the fix becomes algorithmic (less data movement, lower precision) or moves hardware unit.

**Difficulty:** senior.

---

## Question 5 — DataLoaders and memory for large robot datasets

**Question:** "`train.py` uses `DataLoader(num_workers=0)` on an in-RAM dataset. How does this
change for 10M transitions with multi-camera video that doesn't fit in RAM?"

**What is being probed:** The `Dataset`/`DataLoader` contract, worker parallelism, and streaming
formats for video-heavy robot data (the LeRobotDataset v3 problem).

**Strong answer:** `SO100ChunkDataset` loads the whole zarr store eagerly into RAM;
`num_workers=0` is fine because `__getitem__` is cheap (per-sample normalization only). At 10M
transitions with video: stop loading eagerly — use lazy chunked zarr reads or LeRobotDataset v3's
per-camera concatenated MP4 shards, so reading one episode doesn't decode the whole store. Set
`num_workers>0` so video decode/augmentation runs in worker processes parallel to the GPU step,
with `worker_init_fn` opening per-worker file handles (zarr/MP4 readers aren't reliably fork-safe
shared across workers). Use `pin_memory=True`, `persistent_workers=True`, and tune
`prefetch_factor` against measured GPU utilization, not guesswork. For scale beyond one machine's
storage, switch to an `IterableDataset` over sharded Parquet (Ray Data / `StreamingLeRobotDataset`),
shuffling at shard level with a bounded buffer rather than a global shuffle. Trade-off: eager
in-RAM loading is simpler and faster per step but caps dataset size at host memory; streaming
trades some throughput and shuffle quality for unbounded scale.

**Follow-ups:**
- *Why can workers be slower?* If per-sample work is cheap, IPC/pickling batches costs more than
  it saves — profile before adding workers.
- *Shuffling an unbounded stream?* Shard-level shuffle plus a bounded in-memory reservoir buffer;
  document buffer size since it sets shuffle quality.
- *`worker_init_fn` purpose?* Opens per-process file handles/decoders after fork/spawn so workers
  don't share a single reader object.

**Red flags:** No map-style/iterable distinction; "more workers is always faster"; no plan for
data outgrowing RAM.

**Teach yourself:** Map-style `Dataset` suits cheap random access; `IterableDataset` suits streams
where random access is expensive. `num_workers>0` forks/spawns processes running `__getitem__`
calls, sidestepping the GIL for I/O/decode-heavy work at the cost of process/IPC overhead.

**Difficulty:** senior.

---

## Question 6 — Profiling a slow training loop

**Question:** "A teammate says training is 'slow.' Walk me through finding out why, from first
command to root cause."

**What is being probed:** A real profiling methodology — hypothesis-and-measure, not
guess-and-check tool-name-dropping.

**Strong answer:** First, a baseline number (steps/sec) and GPU utilization (`nvidia-smi
dmon`/`nvtop`) during a step. Low utilization means the bottleneck is upstream — data loading,
host-to-device transfer, CPU preprocessing — not the model. I reach for `py-spy` first (sampling,
safe to attach externally, low overhead) to see if time is stuck in `DataLoader.__next__`, a
`.item()` sync point, or a naive Python-level normalization loop. If it's CPU-side Python, switch
to `cProfile` on a short reproducer (20 steps — it has real overhead) or `line_profiler` once a
specific function is suspected. If GPU utilization is high but throughput is still low, switch to
`torch.profiler` with CUDA activity recording to see the forward/backward/optimizer split and spot
excessive small kernel launches (a fusion opportunity). For custom-kernel or TensorRT-export
mismatches, `nsys` gives the full CPU/GPU timeline. On `hw3/train.py` specifically I'd suspect:
`num_workers=0` starving the GPU once real decode work exists, or synchronous checkpoint saves
(full `model_state_dict` + normalizer + metadata) blocking the loop on every new-best epoch.
Discipline: change one thing, remeasure the same metric, don't stack speculative fixes.

**Follow-ups:**
- *py-spy vs cProfile?* py-spy for production/long-running/uninstrumented code; cProfile for a
  short controlled reproducer needing exact call counts.
- *Profiling GPU-bound torch code?* `torch.profiler` with `ProfilerActivity.CUDA`; look at kernel
  time vs launch overhead.
- *Common false lead?* Blaming the architecture when the real cause is `.item()`/`.cpu()` syncs or
  an unbatched Python normalization step.

**Red flags:** Rewriting the model or adding `torch.compile` before measuring; no
sampling-vs-deterministic distinction.

**Teach yourself:** Sampling profilers (py-spy) snapshot the call stack periodically — low
overhead, statistically approximate. Deterministic profilers (cProfile) instrument every call —
exact but higher overhead. GPU work is asynchronous relative to the host; wall-clock timers around
a CUDA call without `torch.cuda.synchronize()` measure launch time, not execution.

**Difficulty:** senior/staff.

---

## Question 7 — Concurrency: asyncio, multiprocessing, and the GIL

**Question:** "Building the client side of async policy serving (LeRobot's PolicyServer/RobotClient
over gRPC) — where do you use asyncio, where multiprocessing, and why?"

**What is being probed:** Correct GIL mental model — I/O-bound vs CPU-bound work, a common senior
gap (threads for CPU work, processes for I/O work — both wrong).

**Strong answer:** The GIL means one thread executes Python bytecode at a time per process;
threads and asyncio don't parallelize CPU-bound Python, but I/O calls release the GIL while
waiting, so they're right for I/O-bound work. On the robot client (camera read, gRPC round-trip,
disk logging — all I/O-bound), I'd use `asyncio` with an `asyncio.Queue` between capture and send
coroutines: full concurrency, no thread overhead, natural fit for gRPC's async stubs. For
CPU-bound heavy-per-call work — video decode/resize before sending frames, or the 1 kHz
interpolation/F-T filtering loop the deployment note flags as needing to run independently — use a
separate process or, for genuinely hot numeric loops, a C++ extension (Question 12) so it never
fights the GIL. Anti-pattern: putting `.item()`-heavy post-processing inside the event loop —
CPU-bound conversion blocks the whole loop, stalling the capture coroutine too; offload via
`loop.run_in_executor`. Safety-critical detail from the notes: LeRobot's async gRPC transport
pickles Python objects, which produced a real CVE (CVE-2026-25874, RCE via unsafe deserialization)
— never use raw `pickle` across a network-reachable RPC boundary; use a schema'd serializer
instead.

**Follow-ups:**
- *Why doesn't asyncio speed up CPU-bound work?* Cooperative single-threaded concurrency — a
  coroutine only yields at `await`; no `await` means it monopolizes the loop.
- *Why processes, not threads, for CPU-bound Python?* Each process has its own GIL, giving real
  parallelism; NumPy/PyTorch kernels are an exception since they release the GIL internally.
- *Avoiding pickling overhead for big arrays across processes?* Shared memory
  (`multiprocessing.shared_memory` or Arrow) for zero-copy views.

**Red flags:** "asyncio speeds up CPU-bound code"; unaware pickle-over-RPC is a security risk.

**Teach yourself:** CPython's GIL serializes bytecode execution per process. I/O-bound work
releases the GIL while waiting, so threads/asyncio give real concurrency there; CPU-bound
pure-Python work doesn't, so only separate processes or GIL-releasing native code parallelize it.

**Difficulty:** senior.

---

## Question 8 — Streaming large datasets: zarr, parquet, memory mapping

**Question:** "`hw3` stores raw teleop as zarr (12-step chunks, Blosc-zstd). At fleet scale —
millions of episodes — what changes, and why did LeRobot move from one Parquet file per episode
to chunked shards (v2 to v3)?"

**What is being probed:** Understanding chunked array/columnar formats and why file-per-record
schemes break at scale independent of total bytes.

**Strong answer:** `ZarrEpisodeWriter` chunks each field at `(12, dim)` with Blosc-zstd
(level 3, shuffle 2), flushing every 12 steps, with a cumulative `meta/episode_ends` boundary
array so an episode can be discarded by truncation — good up to thousands of episodes across a
handful of stores. At millions of episodes, the LeRobot v3 migration's real driver is filesystem
and Hub limits from *one file per episode* — listing latency and per-request overhead degrade
regardless of total data volume. v3 packs many episodes into chunked Parquet files and concatenates
video into per-chunk MP4 (`videos/<camera>/<chunk>/file.mp4`), with `meta/` holding offset
bookkeeping so a single episode stays addressable by a byte/frame range. General lesson: access
pattern should drive file layout, and file count is a resource like disk space; Parquet's
row-group chunking also lets readers skip unused columns without touching video bytes. For memory
mapping: `np.load(path, mmap_mode='r')` or zarr's lazy reads give an array-like object over a
multi-terabyte store where only accessed chunks page in from disk — essential once the dataset
exceeds RAM, and the mechanism `StreamingLeRobotDataset` builds on.

**Follow-ups:**
- *Why Blosc/zstd over gzip?* Blosc is array-aware with a shuffle filter tuned for similar
  consecutive float values, fast enough (multi-GB/s) not to bottleneck I/O.
- *Why chunk size 12?* Flush granularity — a crash loses ~1.2s of data at 10 Hz; too small and
  per-chunk overhead dominates.
- *MCAP vs Parquet?* MCAP for raw time-indexed multimodal fleet logs (fast seeking); Parquet/v3
  for curated columnar training shards (column pruning, Arrow interop).

**Red flags:** Not knowing "millions of small files" is a real problem independent of disk space;
no raw-log vs curated-format distinction.

**Teach yourself:** Zarr stores N-D arrays as independently compressed, addressable chunks for
out-of-core access. Parquet stores tabular data column-wise in row groups, independently
compressed and statistics-indexed, so readers skip whole groups/columns. `mmap` maps a file into
virtual memory; the OS pages in on access — array-like random access without an explicit load.

**Difficulty:** senior.

---

## Question 9 — Reproducibility and seeding

**Question:** "`train.py` seeds a `random_split` generator; hw4's PPO seeds environments. What's
your full reproducibility checklist, and where does it actually break down?"

**What is being probed:** Full enumeration of nondeterminism sources in a torch/numpy/sim loop,
plus honesty about the limits of reproducibility.

**Strong answer:** Seed, in pipeline order: Python `random`, `numpy.random` (prefer an explicit
`np.random.Generator` instance over global state — hw3's DAgger `reset` key restores
`env.rng.bit_generator.state` to replay a scenario, exactly the right controllable-RNG pattern),
`torch.manual_seed`/`cuda.manual_seed_all`; the simulator's own RNG separately (MuJoCo's
`_apply_scene_reset_randomization` uses `np.random` through the env, not a global seed); the
DataLoader's split/shuffle generator and, if `num_workers>0`, each worker's seed via
`worker_init_fn`. Set `cudnn.deterministic=True`/`use_deterministic_algorithms(True)` only when
debugging a specific discrepancy — it costs real throughput. Pin library versions in the lockfile,
since numerics shift across versions even with identical seeds. Log git commit, resolved config,
and dataset snapshot hash into every checkpoint (the model-registry pattern). Breaks down at:
multi-GPU all-reduce ordering nondeterminism; non-associative floating-point atomic-add kernels
not fully fixed by deterministic flags; simulator sensitivity to platform-level BLAS/compiler
differences even with an identical seed. Pragmatically I aim for statistical reproducibility plus
explainability (logged seeds/versions), not bit-exact guarantees across hardware generations.

**Follow-ups:**
- *Why an explicit `Generator` over global `np.random.seed`?* Global state is shared/mutated by
  every call site including third-party code, making order matter; an explicit instance is a
  controllable value, as hw3's DAgger replay shows.
- *Does `cudnn.deterministic=True` change results or just repeat them?* Can pick a different
  (often slower) kernel algorithm, so the trajectory may differ slightly from the non-deterministic
  run with "the same" seed.
- *Reproducing an old unlogged bug report?* Often can't — argument for non-optional
  seed/version/config logging from day one.

**Red flags:** "`torch.manual_seed(42)` is enough"; claiming multi-GPU bit-reproducibility without
qualification.

**Teach yourself:** Reproducibility needs every independent RNG source seeded: language, framework,
env/simulator, and data-loading order. GPU determinism is separate and weaker than seeding — some
kernels choose algorithms non-deterministically for speed even with all seeds fixed.

**Difficulty:** senior.

---

## Question 10 — Config management at scale

**Question:** "Dozens of training configs vary by action space, policy type, chunk size, dataset —
like `hw3/scripts/train.py`'s CLI flags. How do you manage config so it doesn't become
unmaintainable argparse?"

**What is being probed:** Composability, validation, and traceability requirements for a
production ML config system, tied to the registry pattern in the notes.

**Strong answer:** argparse is fine for ten flags; it stops scaling once hyperparameters vary
per-policy-type and flags only make sense in combination (e.g. obstacle-mode only applies to the
single-cube env). Move to hierarchical structured config — Hydra (compose from YAML groups,
override any leaf from CLI) or typed dataclasses/Pydantic models with explicit constructors,
owned by one `TrainConfig`. The concrete wins over raw argparse: validation at parse time (reject
`chunk_size=0` before touching a GPU, not after 20 minutes); composability (a new experiment is a
new YAML file, not new `if args.policy == ...` branches in `train.py`); traceability — the exact
resolved config gets serialized into the checkpoint alongside the dataset snapshot hash and git
commit, exactly what the registry pattern requires, without which a failing canary can't be traced
to what produced it. Concretely, the note's flagged `hw3` bug — `main()` reads `args.extra_zarr`
but the parser never defines `--extra-zarr` — is exactly what a schema with a required field and a
default-construction test catches in CI instead of an `AttributeError` at someone's first run.

**Follow-ups:**
- *Hydra vs plain dataclass+YAML?* Hydra earns its complexity for multirun sweeps and
  plugin-based launchers; a validated dataclass hierarchy is simpler for a smaller team.
- *Keeping secrets out of committed configs?* Env vars or a secrets manager referenced by name,
  never a literal value in a committed YAML.
- *Failure mode of "config as a dict"?* Silent typos ignored instead of erroring; a schema turns
  them into load-time errors.

**Red flags:** No opinion beyond "argparse is fine"; no link between config and reproducibility.

**Teach yourself:** A config system needs composability (build from reusable pieces), validation
(catch bad values before an expensive job), and traceability (resolved config recoverable from any
trained artifact) — independent concerns regardless of tool choice.

**Difficulty:** senior.

---

## Question 11 — Logging and observability

**Question:** "Running DAgger across many episodes (`dagger_eval.py`), then training on the
aggregated data. What do you log, at what granularity, and how does it connect to debugging a
field failure weeks later?"

**What is being probed:** Structured logging with consistent IDs threading collection, training,
and deployment — not "I use `logging.info`."

**Strong answer:** Three granularities, one ID scheme. Episode-level: an explicit id (or
`(session_timestamp, episode_index)`) plus source (teleop vs DAgger takeover) — the repo already
tracks `num_dagger_episodes` into the checkpoint filename, the right instinct generalized.
Step-level during DAgger: human- vs policy-controlled flag, key events, and which chunk
index/timestep an action came from, so a bad action traces to a specific inference call. Training:
structured (JSON) logs keyed by run id, epoch, dataset snapshot hash — loss components, gradient
norm, LR, and periodically a cheap mini-eval success rate so a regression shows up before the
nightly full eval. Deployment: per-episode records (policy id, dataset id, IC id, success,
completion time), latency histograms (p50/p95/p99), queue depth, safety-filter activations, peak
force — all tagged with the policy's registry id (per the deployment note's telemetry list). The
connective tissue: episode id → dataset snapshot hash → registry entry → deployed policy id →
field telemetry, so a bad field action traces back to the training episodes that most influenced
it. `structlog`/JSON-formatted `logging` with bound context, not string-formatted lines.

**Follow-ups:**
- *print vs logging?* Levels, structured/JSON output, routing — none of which `print` gives, and
  what you'd otherwise grep a 10 GB file for.
- *Minimum viable telemetry, single cell vs fleet?* Single cell: per-episode success + video link.
  Fleet: full registry-joined schema (general practice, not vendor-verified for Agile Robots).
- *Avoiding logging as its own bottleneck at 200 Hz?* Route high-rate sensor streams to MCAP, keep
  the structured logger for per-episode/per-decision events only.

**Red flags:** Free-text `print()` as the only strategy; no ID linking training to field failures.

**Teach yourself:** Observability needs three connected layers: data lineage (raw episodes →
dataset snapshot), training telemetry (metrics tagged by run/config), and production telemetry
(per-decision records tagged by deployed policy id). Structured logging with correlation IDs makes
all three queryable after the fact.

**Difficulty:** senior.

---

## Question 12 — C++ interop: pybind11 and torch extensions

**Question:** "The 1 kHz joint-interpolation/force-torque loop the deployment note mentions can't
run fast enough in pure Python. How do you move it to C++, and what does the Python interface
look like?"

**What is being probed:** Practical pybind11/nanobind knowledge, zero-copy NumPy interop, and
judgment about what to move to C++ versus keep in Python.

**Strong answer:** First confirm via profiling (Q6) the loop is genuinely CPU-bound
Python-interpreter overhead, not I/O that C++ wouldn't fix either. Write the interpolation/filter
core as a small C++ class (`JointInterpolator`) exposed via pybind11 or nanobind (smaller
binary, faster compile, per the notes' production-Python survey). Keep the Python interface
NumPy-native: `py::array_t<float>` with `c_style | forcecast` buffer requests so C++ gets a
zero-copy view into the array's own memory rather than a silent copy — cheap for small action
vectors, not for full observation frames. Release the GIL inside the C++ call
(`py::gil_scoped_release`) for anything not touching Python objects, so the interpolation loop
doesn't block an asyncio event loop handling network I/O elsewhere (Q7). Build with
`scikit-build-core`/CMake into a wheel alongside the rest of the package (Q2), with compiler/ABI
pinned the same way CUDA/TRT versions are pinned — an ABI mismatch between a prebuilt `.so` and
the interpreter loading it is a classic hard-to-debug production failure. Deliberately not moved
to C++: training code, config parsing, orchestration — anything easier to get right in Python that
isn't the actual bottleneck.

**Follow-ups:**
- *pybind11 vs nanobind?* nanobind: newer, C++17+, faster compile, smaller binaries — pick for a
  new hot-path extension; pybind11 for broader compatibility/existing codebases.
- *Testing a pybind11 extension?* pytest calling in directly, plus a numerical cross-check against
  a reference NumPy implementation on fixed inputs; C++-level unit tests for edge cases.
- *torch C++ extensions vs plain pybind11?* `torch.utils.cpp_extension` is for ops needing
  autograd inside the training graph; plain pybind11 is for non-differentiable control-loop code.

**Red flags:** Proposing to rewrite the whole pipeline in C++ without localizing the bottleneck;
unaware pybind11 can silently copy arrays; no GIL-release awareness.

**Teach yourself:** pybind11/nanobind generate glue for Python to call C++ with NumPy arrays as
typed buffers; zero-copy means the C++ side gets a pointer into the array's own memory (via the
buffer protocol) — request it explicitly. GIL must be held for Python objects but released around
long pure-C++ work. Torch's separate extension mechanism exists specifically for autograd-graph
ops.

**Difficulty:** staff.

---

## Question 13 — Code review habits

**Question:** "Reviewing a PR that adds a new obstacle-avoidance policy variant to a repo
structured like `hw3` — new dataset keys, a new policy class, a training flag. What do you look
for, in order?"

**What is being probed:** Review priorities ordered by cost-to-fix-later, and systems-level
thinking about cross-stage pipeline consequences applied to review.

**Strong answer:** First, correctness of numerically load-bearing pieces: does the new action
space's delta match `compute_actions.py`'s convention — a sign/ordering mismatch here doesn't
crash, it silently trains on wrong labels and surfaces as "the policy doesn't work" three stages
later. Second, contract consistency across the pipeline: does a new state key get sliced
identically in `obs_to_state` as in the training loader (the note flags a real historical
6-dim-vs-5-dim `state_joints` bug in exactly this spot); does `apply_action` handle the new
action's semantics correctly (delta-to-command vs absolute); does `build_policy` still accept
whatever `load_checkpoint` passes so old checkpoints load. Third, reproducibility: any new unseeded
`np.random` call, versus the one accepted existing discrepancy the note documents. Fourth, test
coverage: a unit test with a hand-checkable expected value for the new delta/normalization logic,
plus a smoke-eval NaN check. Fifth, evaluation rigor: fixed-seed comparison against baseline, not
"I ran it once" — tying to the evaluation note's insistence on paired trials and CIs over point
estimates. Style/naming comes last — cheap to fix in a follow-up. Meta-habit: ask what the change
assumes is true elsewhere in the pipeline and whether that's documented or only implicit, since
most real bugs live at exactly those cross-stage assumptions.

**Follow-ups:**
- *Reviewing numerically subtle math (a new quaternion convention)?* Require a unit test with a
  hand-computed example (e.g. a 90° rotation) so review verifies the test's intent, not mental
  Hamilton-product derivation.
- *Block on missing tests vs follow-up ticket?* Block for anything touching label-generation or
  normalization (silently wrong); follow-up ticket fine for additive low-blast-radius features.
- *A diff detail that makes you slow down?* Any change to an existing normalization/slicing/sign
  convention without a test or explicit PR callout.

**Red flags:** Reviewing only style; not checking cross-stage key/flag consistency; approving a
policy-affecting change without asking how it was evaluated.

**Teach yourself:** Prioritize silent numerical/label bugs (wrong sign, wrong slice, unseeded
randomness) over missing tests over style — silent bugs are the expensive-to-detect category. In
multi-stage pipelines, watch for implicit contracts between stages (e.g. state-key ordering must
match between loader and `obs_to_state`) that no type system enforces and that break silently when
one side changes alone.

**Difficulty:** senior/staff.

---

## Live-Coding Questions (10, with solutions)

Standard library, NumPy, and (where noted) PyTorch only. These are inline reference solutions for
live-coding prompts — unlike `03_coding_exercises/ex01-ex10`, they are not backed by a separate
`exercise.py` / `solution.py` / `test_exercise.py` harness.

### LC1. Sliding-window valid chunk-start indices

**Prompt:** Given `episode_ends` (cumulative boundaries, like zarr's `meta/episode_ends`) and
chunk size `H`, return every valid start `i` such that `[i, i+H)` stays inside one episode — the
contract of `build_valid_indices` in `hw3/dataset.py`.

```python
import numpy as np

def build_valid_indices(episode_ends: np.ndarray, chunk_size: int) -> np.ndarray:
    starts = np.concatenate(([0], episode_ends[:-1]))
    valid = []
    for start, end in zip(starts, episode_ends):
        length = end - start
        if length >= chunk_size:
            valid.append(np.arange(start, end - chunk_size + 1))
        # episodes shorter than chunk_size contribute nothing
    return np.concatenate(valid) if valid else np.empty(0, dtype=np.int64)

# build_valid_indices([5, 8, 30], H=4): episode [0,5) -> [0,1]; [5,8) length 3<4 -> dropped; [8,30) -> [8..26]
```
Each episode of length `L` contributes `max(0, L-H+1)` samples; short episodes drop silently —
this matches the note's measured behavior exactly.

### LC2. Fixed-capacity ring buffer

**Prompt:** Store the last `N` observations, overwriting the oldest when full, O(1) push, read the
last `k` in order.

```python
import numpy as np

class RingBuffer:
    def __init__(self, capacity: int, dim: int, dtype=np.float32):
        self.capacity, self.buf = capacity, np.zeros((capacity, dim), dtype=dtype)
        self.ptr, self.size = 0, 0

    def push(self, x: np.ndarray) -> None:
        self.buf[self.ptr] = x
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def last(self, k: int) -> np.ndarray:
        k = min(k, self.size)
        idx = (self.ptr - np.arange(k, 0, -1)) % self.capacity
        return self.buf[idx]
```
O(1) push, no reallocation; `last(k)` uses modular indexing instead of shifting the array.

### LC3. Quaternion normalization and relative rotation

**Prompt:** Given `q_t`, `q_{t+1}` as `(w,x,y,z)`, compute `q_rel = q_{t+1} * conj(q_t)`,
normalized — matches `_ee_full_delta` in `compute_actions.py`.

```python
import numpy as np

def normalize_quat(q, eps=1e-8):
    return q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), eps)

def quat_conj(q):
    w, x, y, z = q[...,0], q[...,1], q[...,2], q[...,3]
    return np.stack([w, -x, -y, -z], axis=-1)

def quat_mul(q1, q2):
    w1,x1,y1,z1 = q1[...,0],q1[...,1],q1[...,2],q1[...,3]
    w2,x2,y2,z2 = q2[...,0],q2[...,1],q2[...,2],q2[...,3]
    w = w1*w2 - x1*x2 - y1*y2 - z1*z2
    x = w1*x2 + x1*w2 + y1*z2 - z1*y2
    y = w1*y2 - x1*z2 + y1*w2 + z1*x2
    z = w1*z2 + x1*y2 - y1*x2 + z1*w2
    return np.stack([w, x, y, z], axis=-1)

def relative_rotation(q_t, q_t1):
    q_t, q_t1 = normalize_quat(q_t), normalize_quat(q_t1)
    return normalize_quat(quat_mul(q_t1, quat_conj(q_t)))
```
Normalize inputs to guard against composition/interpolation drift; normalize `q_rel` to guard the
downstream Euler conversion. `q` and `-q` represent the same rotation — pick the `w>=0` sign for
consistency.

### LC4. Vectorized (batched-over-envs) GAE

**Prompt:** GAE's time recurrence can't fully vectorize. Given `rewards`, `values`, `dones` of
shape `(T, num_envs)` and `last_val` `(num_envs,)`, compute advantages vectorized over envs —
matches `hw4_reinforcement_learning/rl/buffers.py`.

```python
import numpy as np

def compute_gae(rewards, values, dones, last_val, gamma, lam):
    T, num_envs = rewards.shape
    advantages = np.zeros((T, num_envs), dtype=np.float32)
    next_adv, next_val = np.zeros(num_envs, dtype=np.float32), last_val
    for t in reversed(range(T)):
        not_done = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_val * not_done - values[t]
        next_adv = delta + gamma * lam * next_adv * not_done
        advantages[t] = next_adv
        next_val = values[t]
    return advantages
```
The time axis stays a sequential loop; every op inside is vectorized across `num_envs` — you never
write a nested Python loop over environments. Matches `buffers.py`'s
`delta = r + gamma*next_val*not_terminal - v`, `advantage = delta + gamma*lam*advantage*not_terminal`.

### LC5. Welford's online mean/std

**Prompt:** 10M transitions don't fit in RAM like `Normalizer.from_data` assumes. Compute a
running mean/std in one pass, numerically stably.

```python
import numpy as np

class WelfordNormalizer:
    def __init__(self, dim):
        self.n, self.mean, self.m2 = 0, np.zeros(dim, np.float64), np.zeros(dim, np.float64)

    def update(self, batch):
        for x in batch:
            self.n += 1
            delta = x - self.mean
            self.mean += delta / self.n
            self.m2 += delta * (x - self.mean)

    @property
    def std(self):
        return np.sqrt(self.m2 / max(self.n - 1, 1))
```
Avoids the catastrophic cancellation of `E[x^2]-E[x]^2`, O(dim) memory regardless of stream
length — the single-pass analogue of `Normalizer.from_data`'s one-shot batched call.

### LC6. ACT-style temporal ensembling across overlapping chunks

**Prompt:** Combine the last `K` predicted action chunks covering the current timestep with
exponential weights `w_i = exp(-m*i)`, `i=0` oldest — the deployment note's ACT formula.

```python
import numpy as np

def temporal_ensemble(candidate_actions: np.ndarray, m: float = 0.01) -> np.ndarray:
    K = candidate_actions.shape[0]
    weights = np.exp(-m * np.arange(K))
    weights /= weights.sum()
    return (weights[:, None] * candidate_actions).sum(axis=0)
```
Smaller `m` weights all `K` predictions more evenly (faster incorporation of new observations);
larger `m` concentrates weight on `w_0`, i.e. trusts the OLDEST chunk more — matches the note's
"w_0 on the oldest prediction, smaller m = faster incorporation of new observations." Extra
inference compute, no retraining; the note flags it can trigger protective stops at high inference
delay since it averages across possibly different behavioral modes.

### LC7. Action safety clamp and rate limiter

**Prompt:** Sanitize a raw policy action given the previous action, joint limits, and a max
per-step delta before sending to hardware.

```python
import numpy as np

def sanitize_action(raw_action, prev_action, joint_low, joint_high, max_rate):
    if not np.all(np.isfinite(raw_action)):
        return prev_action.copy()
    clamped = np.clip(raw_action, joint_low, joint_high)
    delta = np.clip(clamped - prev_action, -max_rate, max_rate)
    return prev_action + delta
```
Layer 1 of the deployment note's safety stack (NaN check, clamp to joint position limits, rate
limit between consecutive actions), run before any CBF-QP filter — a NaN in a chunk must never
reach hardware. Order matters: clamping before rate-limiting means an out-of-range raw action gets
pulled to the joint boundary first, and the rate limit then bounds how fast the commanded position
can move toward that boundary — clamping after rate-limiting could let a rate-limited-but-still
out-of-range value slip through and only clamps in the same step, changing the trajectory near
joint limits.

### LC8. Vectorized Wilson score CI, batched over tasks

**Prompt:** Given arrays of successes `k` and trials `n` for many tasks, return the Wilson 95% CI
for each, vectorized — matches the evaluation note's formula.

```python
import numpy as np

def wilson_ci(k, n, z=1.96):
    p = k / n
    denom = 1.0 + z**2 / n
    center = (p + z**2 / (2*n)) / denom
    half = z * np.sqrt(p*(1-p)/n + z**2/(4*n**2)) / denom
    return center - half, center + half

# wilson_ci([16,40],[20,50]) -> ([0.58,0.67],[0.92,0.89]), matches the note
```
Vectorized across an arbitrary number of tasks/policies — the per-task regression-gate computation
a nightly eval job would run.

### LC9. Greedy farthest-point coreset selection

**Prompt:** Given `N` embeddings, greedily select `k` maximizing minimum distance to the selected
set, without an O(N²k) Python double loop.

```python
import numpy as np

def farthest_point_coreset(embeddings, k, seed=0):
    rng = np.random.default_rng(seed)
    n = embeddings.shape[0]
    selected = [rng.integers(n)]
    min_dist = np.full(n, np.inf)
    for _ in range(k - 1):
        dist = np.linalg.norm(embeddings - embeddings[selected[-1]], axis=1)
        min_dist = np.minimum(min_dist, dist)
        selected.append(int(np.argmax(min_dist)))
    return np.array(selected)
```
Each iteration is O(N) vectorized work, giving O(Nk) total instead of an O(N²) all-pairs matrix —
the practical version of diversity/coverage coreset metrics for data curation.

### LC10. Async producer/consumer with backpressure

**Prompt:** Sketch an asyncio producer (camera frames) and consumer (inference) linked by a
bounded queue so a slow consumer applies backpressure.

```python
import asyncio

async def capture_frames(queue, num_frames):
    for i in range(num_frames):
        frame = await get_camera_frame_async(i)
        await queue.put(frame)          # blocks if full: backpressure
    await queue.put(None)

async def run_inference(queue):
    while True:
        frame = await queue.get()
        if frame is None:
            break
        action = await infer_async(frame)
        await apply_action_async(action)

async def main(num_frames):
    queue = asyncio.Queue(maxsize=4)     # bounded -> real backpressure
    await asyncio.gather(capture_frames(queue, num_frames), run_inference(queue))
```
A bounded queue is what makes this backpressure rather than an unbounded buffer hiding a slow
consumer until memory blows up; `maxsize` should follow the latency budget — how many frames you
tolerate in flight before capture stalls waiting on inference.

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
- Local: `hw3_imitation_learning/hw3/dataset.py`, `model.py`, `eval_utils.py`, `teleop_utils.py`,
  `scripts/compute_actions.py`, `scripts/train.py`, `scripts/dagger_eval.py` (read directly for
  this note; see also `sim/research_notes/repo_hw3_imitation_learning.md`)
- Local: `hw4_reinforcement_learning/rl/buffers.py` (GAE recurrence, read directly for LC4)
- `sim/research_notes/07_evaluation_deployment_mlops.md` (statistics, deployment latency budgets,
  MLOps canary/registry, data infrastructure, production-Python expectations)

All MLOps tooling numbers and the CVE identifier are as reported in
`07_evaluation_deployment_mlops.md`; anything not traceable to that note or to code read directly
in this repository (Welford's algorithm, GIL semantics, general asyncio/pybind11 mechanics) is
standard computer-science background, not a claim about Agile Robots' internal engineering stack.
