# Exercise 10: Robot Data Pipeline Engineering (Episode Store)

**Time budget:** 30-40 minutes (broader systems exercise -- six pieces of one
coherent pipeline; if time is short, focus on `compute_actions` and
`filter_idle_segments` first, and talk through the rest at a design level).

## Interview framing

> "This role owns the pipeline that turns raw robot data into deployed
> models -- collection, storage, curation, all of it. I want to see how
> you'd actually engineer the storage layer for that: variable-length
> episodes, schema validation so garbage capture never silently reaches
> training, action computation with correct episode boundaries (a classic
> subtle bug: leaking a delta across two unrelated episodes), redundant-data
> filtering, resampling multi-rate sensors onto one clock, and merging
> datasets from multiple collection sessions without duplicating data. This
> mirrors what hw3's `ZarrEpisodeWriter` / `compute_actions.py` /
> `dataset.py` do with zarr; here it's numpy-only so we can talk through
> every line together. Implement the six TODOs in `exercise.py`. Talk
> through your design as you go -- I'm listening for how you reason about
> the episode-boundary edge cases, not just whether the final number
> matches."

A strong solution shows:

- Correct handling of episode boundaries *everywhere*: `compute_actions`
  never computes a delta across two episodes, `filter_idle_segments` never
  merges or reorders episodes, `resample_to_rate` never interpolates across
  a boundary, `append_episode` extends `episode_ends` incrementally rather
  than recomputing it from scratch.
- Defensive schema validation that actually catches bad data before it
  reaches training, with clear error messages, not a bare `assert`.
- Vectorized numpy over each episode's slice, with a Python-level loop only
  over *episodes* (cheap, since there are orders of magnitude fewer episodes
  than steps) -- not a per-timestep loop.
- Systems-level narration while coding: what a 1-step episode does to each
  function, why a gripper "action" is absolute rather than a delta, why
  merging datasets needs de-duplication in the first place.

## Problem statement

Implement, in `exercise.py`:

1. `validate_episode_schema(episode)` -- shape/dtype/monotonic-timestamp
   validation for one episode's dict-of-arrays.
2. `EpisodeStore.append_episode(episode)` -- validate, then append into the
   store's flat concatenated arrays and extend `episode_ends`.
3. `compute_actions(store, action_space)` -- per-episode delta actions for
   `"ee_xyz"`, `"joints"`, or `"full_ee"`, with correct boundary handling.
4. `filter_idle_segments(store, velocity_threshold, min_idle_len)` -- strip
   redundant standing-still stretches, keeping episode boundaries intact.
5. `resample_to_rate(store, hz)` -- timestamp-based interpolation onto a
   fixed control rate, per episode.
6. `merge_stores(stores)` -- concatenate multiple stores, de-duplicating
   identical episodes by content hash.

All six signatures already exist in the stub with full docstrings; only the
bodies (marked `raise NotImplementedError("TODO")`) need filling in. This
mirrors `hw3_imitation_learning/hw3/teleop_utils.py::ZarrEpisodeWriter`,
`scripts/compute_actions.py`, and `hw3/dataset.py` from the ETH
robot-learning course, reduced to plain numpy so the whole pipeline runs
without MuJoCo, zarr, or a GPU, and the test suite executes in well under a
second.

`EpisodeStore.save`/`.load`, `manifest_hash`, `episode_ranges`,
`get_episode`, the quaternion helpers, and `dataset_statistics` are given,
fully implemented, in both files -- read them, they're the plumbing the six
TODOs build on.

## Background

### Why flat arrays + `episode_ends`, not a list of episodes?

A robot dataset is fundamentally a set of variable-length trajectories. The
naive representation is a Python list of per-episode dicts-of-arrays. The
representation this exercise (and hw3's zarr store) actually uses is
different: every field is *one* array spanning the whole dataset, and a
separate small array of cumulative boundaries recovers episode structure:

```
flat state_ee_xyz:  [ep0 step0, ep0 step1, ep0 step2, ep1 step0, ep1 step1, ep2 step0, ...]
                      \_______________________________/ \____________________/ \________/
                              episode 0 (len 3)              episode 1 (len 2)   episode 2

episode_ends:        [3, 5, 6, ...]   # cumulative END index of each episode
episode i's range:   [episode_ends[i-1], episode_ends[i])   (0 for i=0)
```

Why this layout wins in practice:

- **Storage/chunking.** A single large, contiguous, dtype-homogeneous array
  compresses far better and chunks far more efficiently (zarr, HDF5, memory-
  mapped numpy) than thousands of small ragged arrays with per-array
  overhead. Random access into any timestep across the whole dataset is
  `arr[flat_idx]` -- O(1), no Python-level indirection through a list of
  episodes first.
- **Vectorized processing.** Every function in this exercise
  (`compute_actions`, `filter_idle_segments`, `resample_to_rate`) still
  loops over *episodes* in Python (because deltas/idle-runs/resampling must
  never cross a boundary), but *within* an episode every operation is a
  vectorized numpy call over that episode's slice -- no per-timestep Python
  loop, because the flat array's slice is already a contiguous numpy view.
- **Training-time random access.** hw3's `SO100ChunkDataset.__getitem__`
  (`hw3/dataset.py`) indexes directly into the flat arrays by a precomputed
  valid-start-index array; `episode_ends` is only consulted once, up front,
  to build that index list (`build_valid_indices`), not on every `__getitem__`
  call.

The cost is that every operation that changes per-episode length (filtering,
resampling, trimming for `compute_actions`) must explicitly recompute
`episode_ends` -- it is *not* automatically consistent the way a list of
lists would be. Every TODO in this exercise that returns a new store gets
this right explicitly; get it wrong and every downstream boundary check
(exercise 3-5's own no-leakage tests) breaks silently.

### Delta actions and the episode-boundary bug

The central subtlety in `compute_actions`: given a flat array of states and
an `episode_ends` array, the *naive* implementation
`actions = states[1:] - states[:-1]` is wrong -- it silently computes a
"delta" between the *last* state of episode i and the *first* state of
episode i+1, which are two physically unrelated situations (a fresh episode
reset, possibly with a randomized cube/obstacle position). This is exactly
the class of bug the "no cross-episode leakage" test in this exercise
targets, and it is exactly what hw3's `compute_actions_for_episodes` avoids
by looping per episode range and always dropping the last step:

```
episode of length L:  s_0, s_1, ..., s_{L-1}
kept transitions:      t=0 .. L-2
    state[t]  = s_t
    action[t] = s_{t+1} - s_t
s_{L-1} is dropped: it has no successor *inside this episode*.
```

The gripper is handled differently on purpose: `action_gripper[t]` is the
**absolute** next gripper reading, not a delta. This mirrors hw3, where
`action_gripper` stores the recorded jaw *control command* (not the achieved
state), because a gripper is naturally driven open-loop by an absolute
target, not a relative nudge -- there's no equivalent of "gripper velocity"
that means anything physically once you're pressing against an object.

### Idle filtering: what "redundant" means for a trajectory

Teleoperated data often contains long near-static stretches -- an operator
pausing to think, holding a grip, or a scripted policy sitting at a way-point.
These steps are individually valid data but, if numerous, they bias
downstream statistics (mean/std, `dataset_statistics`'s `idle_fraction`) and
BC training toward "do nothing," and waste storage. The exercise's
`filter_idle_segments` collapses only *long* stationary runs (below a
velocity threshold, for at least `min_idle_len` consecutive transitions),
keeping the run's endpoints so the trajectory before/after remains
continuous and the episode is never shortened to zero:

```
positions:   p0  p1  p2  p2  p2  p2  p2  p3  p4      (p2 repeated 5x -> idle run)
transitions: 01  12  23  34  45  56  67  78
idle?         N   N   Y   Y   Y   Y   N   N          (vel(23..56) ~ 0)
              run [2,6): length 4 >= min_idle_len=4 -> collapse
kept indices: 0   1   2                6   7   8      (3,4,5 dropped; 2 and 6 kept)
```

### Resampling: aligning multi-rate sensors onto one clock

Real robot pipelines rarely have a single clean control rate: joint
encoders, force-torque sensors, and cameras often sample at different rates
and with jitter. `resample_to_rate` handles the single-store version of this
by projecting one episode's continuous signals onto a regular grid via
per-dimension linear interpolation against the original timestamps
(`np.interp`), while resampling the *discrete* `camera_frame_ids` field by
nearest-neighbor lookup instead -- interpolating a frame id would produce a
meaningless fractional id. Endpoints are preserved exactly (the new grid
always starts at `t[0]` and ends at `t[-1]`, snapping or padding the last
grid point as needed), which is what the "resampling preserves endpoints"
test checks directly.

### Manifest hashing for dataset versioning

`EpisodeStore.manifest_hash()` is a sha256 digest over every array's dtype,
shape, and raw bytes, plus `episode_ends`, in a fixed key order. Two stores
built completely differently (e.g. one freshly recorded, one round-tripped
through `save`/`load`) hash identically iff their content is identical; any
change to any value, or to the number/length of episodes, changes the hash.
This is the same principle as a Git content hash or a zarr consolidated-
metadata checksum -- it lets you answer "is this the dataset version I
trained checkpoint X on?" with a single string comparison, and it's what
`merge_stores`'s per-episode variant (`_episode_hash`) uses to de-duplicate.

## How to run

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/sim/03_coding_exercises/ex10_data_pipeline_episodes
python test_exercise.py                    # tests the reference solution
SIM_IMPL=exercise python test_exercise.py   # tests your own attempt in exercise.py
```

Also runs under pytest (`pytest test_exercise.py`, optionally with
`SIM_IMPL=exercise`). All 13 tests run in well under a second.

## Hints

<details>
<summary>Hint 1 (nudge)</summary>

- `validate_episode_schema`: compare `set(episode)` against `set(ALL_KEYS)`
  first; get `L = episode["timestamps"].shape[0]`; check every array's
  `.shape` against `(L,) + SCHEMA[key][0]`; check
  `np.issubdtype(arr.dtype, np.floating)` matches expectation; finish with
  `np.all(np.diff(episode["timestamps"]) > 0)` for monotonicity (guard L==1:
  `np.diff` of a length-1 array is empty, and that should pass).
- `append_episode`: validate, then `np.concatenate` each array onto
  `self.data[key]`, and append one new cumulative value to `episode_ends`.
- `compute_actions`/`filter_idle_segments`/`resample_to_rate`/`merge_stores`
  all share one shape: loop over `store.episode_ranges()`, do vectorized
  numpy work on each episode's slice, accumulate per-episode results into
  Python lists, and `np.concatenate` once at the end -- never inside the
  loop.

</details>

<details>
<summary>Hint 2 (more structure)</summary>

- `compute_actions`: within one episode's slice, `states = seg[:-1]`,
  `actions = seg[1:] - seg[:-1]` for `"ee_xyz"`/`"joints"`. For `"full_ee"`,
  slice `state_ee_xyz` and `state_ee_quat` together;
  `q_rel = quat_multiply(quat[1:], quat_conjugate(quat[:-1]))`, then
  `quat_to_euler(q_rel)` for the rotation half of the action.
  `action_gripper` is `store.data["state_gripper"][start+1:end]`, independent
  of `action_space`.
- `filter_idle_segments`: `vel = np.linalg.norm(pos[1:]-pos[:-1], axis=1)`,
  `idle = vel < velocity_threshold`; scan `idle` with a two-pointer `while`
  loop for maximal True-runs; for a run `[i, j)` (local) with
  `j - i >= min_idle_len`, set `keep_mask[start+i+1 : start+j] = False`.
- `resample_to_rate`: `n_steps = int(np.floor((t[-1]-t[0])/dt))`,
  `new_t = t[0] + dt*np.arange(n_steps+1)`, then snap/append `t[-1]` as the
  final sample. Interpolate continuous fields column-by-column with
  `np.interp`; find nearest-neighbor indices for `camera_frame_ids` via
  `np.searchsorted`.
- `merge_stores`: nested loop over `stores` then `store.episode_ranges()`;
  hash each episode with the given `_episode_hash`; skip if already seen;
  otherwise accumulate and extend a running `episode_ends`.

</details>

<details>
<summary>Hint 3 (near-complete approach)</summary>

`compute_actions` full per-episode loop body:
```python
for start, end in store.episode_ranges():
    L = end - start
    if L < 2:
        continue
    if action_space == "full_ee":
        pos, quat = store.data["state_ee_xyz"][start:end], store.data["state_ee_quat"][start:end]
        pos_delta = pos[1:] - pos[:-1]
        euler_delta = quat_to_euler(quat_multiply(quat[1:], quat_conjugate(quat[:-1])))
        actions = np.concatenate([pos_delta, euler_delta], axis=-1)
        states = np.concatenate([pos[:-1], quat[:-1]], axis=-1)
    else:
        key = "state_ee_xyz" if action_space == "ee_xyz" else "state_joints"
        seg = store.data[key][start:end]
        states, actions = seg[:-1], seg[1:] - seg[:-1]
    grip = store.data["state_gripper"][start+1:end]
    # append states/actions/grip/np.arange(start, end-1) to running lists;
    # running += L-1; append running to out_ends
```

`filter_idle_segments`'s run-collapse, once you have `idle` for one episode:
```python
i = 0
while i < len(idle):
    if not idle[i]:
        i += 1; continue
    j = i
    while j < len(idle) and idle[j]:
        j += 1
    if j - i >= min_idle_len:
        a, b = start + i, start + j
        if b - a >= 2:
            keep_mask[a+1:b] = False
    i = j
```
After the loop over all episodes, recompute `episode_ends` by summing
`keep_mask[start:end]` per *original* range, then slice `store.data` by
`keep_mask` once.

`resample_to_rate`'s endpoint snap:
```python
n_steps = int(np.floor((t1 - t0) / dt + 1e-9))
new_t = t0 + dt * np.arange(n_steps + 1)
if new_t[-1] < t1 - 1e-9:
    new_t = np.append(new_t, t1)
else:
    new_t[-1] = t1
```

</details>

## Model solution walkthrough

See `solution.py` for the full reference implementation. Key points:

- `validate_episode_schema` checks dtype *kind* (`np.issubdtype(dtype,
  np.floating)`), not exact dtype equality -- a common overly-strict mistake
  is requiring `arr.dtype == np.float32` exactly, which then rejects
  perfectly valid float64 input for no principled reason. The monotonicity
  check uses `np.diff(ts) > 0` (strict), guarded by `L > 1` so a 1-step
  episode (whose `np.diff` is empty) passes trivially rather than raising an
  index error.
- `append_episode` grows `episode_ends` by *appending one value*
  (`prev_total + L`), never by recomputing the whole array from
  `self.data`'s length -- appends are meant to be O(1) amortized, not
  O(num_episodes) each.
- `compute_actions("full_ee")` computes the rotation delta as Euler angles
  from the *relative* quaternion `q_next * conj(q_curr)`, not from
  `q_next - q_curr` (which is not a valid rotation operation at all -- a
  common mistake is treating quaternions as ordinary 4-vectors for
  differencing). It reuses the same `quat_multiply`/`quat_conjugate`/
  `quat_to_euler` helpers hw3's `compute_actions.py` uses, in the same wxyz
  convention.
- `filter_idle_segments` always preserves both endpoints of a collapsed run.
  A common bug here is dropping the run's *first* point too (keeping only
  the last), which silently discards the "moment the robot started sitting
  still," or dropping the run's *last* point (keeping only the first), which
  discards "the moment it started moving again" -- both make the
  post-filter trajectory look like it teleports.
- `resample_to_rate` interpolates continuous fields column-by-column because
  `np.interp` is strictly 1-D; a common bug is calling `np.interp` directly
  on a `(L, D)` array and getting a broadcasting error or, worse, silently
  wrong output if D happens to broadcast against something.
- `merge_stores` hashes on raw bytes + shape + dtype per array (not just a
  handful of summary statistics), so it can never merge two episodes that
  merely have the same *length* or *mean* -- only truly identical data
  de-duplicates.

## Interview follow-up questions

**Q1: Why store flat arrays plus `episode_ends` instead of, say, a Python
list of per-episode numpy arrays? What would you actually lose doing it the
"simple" way?**

Storage efficiency and chunking: a homogeneous flat array compresses far
better with a columnar/chunked format (zarr, HDF5) than thousands of small
ragged arrays with per-object overhead, and it lets you memory-map or
random-access any single timestep in O(1) without walking a list first. You
lose almost nothing in expressiveness -- `episode_ranges()` recovers exactly
the same per-episode view on demand -- but every function that changes
per-episode length has to explicitly maintain `episode_ends` as a separate
invariant instead of getting it "for free" from `len(list_of_arrays[i])`.
The failure mode of getting this layout right is a silent one: forget to
update `episode_ends` after filtering, and every downstream boundary check
(delta actions, resampling) starts leaking across episodes without any
exception being raised -- which is exactly why this exercise's tests check
`episode_ends` explicitly after every mutating operation, not just the final
array shapes.

**Q2: How would you extend this to handle sensors sampled at different
native rates -- say, a 10 Hz proprioceptive stream and a 30 Hz camera?**

Don't force a single `timestamps` array to lie about two different sampling
processes. The cleanest design keeps *per-sensor* timestamp arrays (e.g.
`timestamps_state` and `timestamps_camera`) inside the same episode, and
resampling/alignment becomes an explicit join at *use* time (training-time
`__getitem__`, or an offline `resample_to_rate`-style pass per sensor
group) rather than baked into storage. The choice of join strategy matters:
nearest-neighbor to the lower-rate stream is simplest and what most VLA
pipelines actually use (label each low-rate state with its nearest camera
frame), but it silently introduces up to half a high-rate period of skew;
if visuomotor latency matters (and for contact-rich tasks it does), you'd
log the *actual* wall-clock capture time per sensor and either interpolate
proprioception up to the camera rate or explicitly model the latency as
part of the observation. The single-`timestamps`-array design in this
exercise is the simplified case where everything genuinely shares one
clock, which is common in simulation (every sensor reads at the physics
step) but not on real hardware.

**Q3: What metadata would you log at collection time that this schema is
missing, to make the data more valuable six months from now?**

This is really a data-valuation question in disguise -- unlogged metadata
is unrecoverable metadata. At minimum: (1) **calibration** -- camera
intrinsics/extrinsics and any hand-eye calibration valid *at the time of
that episode* (calibration drifts; a dataset spanning a re-calibration event
without a per-episode calibration reference is subtly inconsistent); (2)
**operator/source identity** -- which human teleoperated it, which policy
checkpoint (and its own manifest hash) generated an autonomous rollout, or
whether it's a scripted expert, since data quality and failure modes
correlate strongly with source and you'll want to filter or reweight by it
later; (3) **task language / goal annotation** -- a free-text or structured
instruction per episode, without which the data can't feed a
language-conditioned VLA at all, retroactively; (4) **software/hardware
version** -- robot firmware version, control-loop rate, gripper hardware
revision, sim asset version (for sim data) -- anything that changes the
data-generating process needs a version stamp so a later regression can be
traced to "this changed"; (5) **outcome/quality label** -- success/failure,
or a partial-credit score, ideally both a cheap automatic check (like hw3's
`check_success`) and a human spot-check flag, since raw demonstrations
without outcome labels can't be used for anything beyond behavior cloning
(no filtered/weighted BC, no offline RL). None of this needs to live in the
per-step arrays this exercise stores -- it belongs in per-episode attrs
(exactly the role `zarr`'s group `.attrs` plays in hw3, or a manifest
document keyed by episode hash here).

**Q4: This dataset needs to scale from ~100 episodes to 10,000 hours. What
in this design breaks first, and what would you change?**

Three things, roughly in the order they'd bite: (1) **In-memory flat
arrays.** `EpisodeStore.data` holding everything in RAM works at
homework scale; at 10k hours it doesn't fit in memory on a single node, so
the flat-array-plus-episode_ends layout needs to move to a chunked,
memory-mapped, or sharded backend (zarr/HDF5/Parquet with row groups,
or per-shard files with a top-level index) where a training job streams
only the shards/chunks it needs, and `episode_ranges()`-style boundary
metadata is loaded eagerly (it's small) while the bulk arrays stay lazy.
(2) **O(N) full-dataset passes.** `manifest_hash`, `dataset_statistics`, and
`merge_stores`'s dedup all touch every byte; at 10k hours that's an
expensive batch job, not something you re-run on every append. The fix is
incremental: hash and compute stats per-shard at write time, and combine
per-shard summaries (a Merkle-tree-style hash of hashes, and streaming
mean/std via Welford's algorithm) rather than re-scanning from scratch.
(3) **Single-writer append.** `append_episode`'s `np.concatenate` is an
O(N) full-array copy per append; at scale, ingestion needs to be genuinely
append-only (new chunks/shards written, not existing arrays resized) with a
separate, cheap index update -- which is exactly why zarr and similar
formats are chunked in the first place, and why this exercise's numpy
"reallocate on every append" implementation is explicitly a toy
simplification, not what you'd ship.

## What a strong senior candidate says

- **Data.** The schema-validation and manifest-hashing pieces are not
  bureaucratic overhead -- they're the mechanism that makes "which exact
  data trained checkpoint X" an answerable question instead of an
  archaeology project six months later. A senior candidate treats
  `manifest_hash` (or its production equivalent) as a first-class join key
  between a training run's config and the exact dataset version it saw, the
  same way you'd version code with a git SHA, and calls out that
  `dataset_statistics`'s `idle_fraction` and per-key std are exactly the
  cheap, always-on signals a data-valuation pipeline should compute at
  ingestion time (not as an afterthought analysis script), because they're
  what tells you *where* to spend the next collection budget -- a dataset
  that's 40% idle-fraction is telling you the collection protocol itself
  needs fixing, not that you need more of the same data.
- **Evaluation.** `compute_actions`'s explicit per-episode boundary handling
  is exactly the discipline that keeps offline evaluation numbers honest: a
  single silently-leaked cross-episode delta in a held-out validation split
  produces one wildly wrong training target (a "teleport" action from one
  scene's cube position to a totally different scene's reset pose), which
  either gets averaged away invisibly in a large dataset or, worse, gets
  hit at exactly the episode boundaries an evaluation policy replays --
  showing up as a mysterious open-loop failure mode that's very hard to
  root-cause without knowing to check this first.
- **Deployment.** `filter_idle_segments` and `resample_to_rate` both exist
  because the training distribution has to match what the deployed policy
  will actually see at inference time: if you train action-chunking on data
  resampled to 10 Hz but deploy the control loop at 15 Hz, or you strip idle
  segments in training data collected from a robot that will, in practice,
  sometimes need to actually hold still (waiting for a part to settle,
  say), you've silently created a train/deploy mismatch that no offline
  validation-loss metric will catch -- only closed-loop evaluation (hw3's
  `eval.py`, or the real robot) surfaces it. This is exactly the "how a
  decision at one pipeline stage affects outcomes at another" reasoning the
  role is hired for: idle-filtering thresholds and resample rates are data
  engineering choices, but they change what the deployed control loop
  experiences.

## Course files this mirrors

- `hw3_imitation_learning/hw3/teleop_utils.py::ZarrEpisodeWriter` -- the
  append/flush/`end_episode`/`discard_episode` incremental-write pattern
  `EpisodeStore.append_episode` is a numpy-only simplification of.
- `hw3_imitation_learning/scripts/compute_actions.py` -- `_ee_full_delta`,
  `compute_actions_for_episodes`, `get_episode_ranges`, `select_action_space`,
  and the quaternion helpers (`quat_conjugate`, `quat_multiply`,
  `quat_to_euler`) this exercise's `compute_actions` and quaternion helpers
  are directly derived from, including the "last step of every episode is
  dropped" convention.
- `hw3_imitation_learning/hw3/dataset.py` -- `load_zarr`,
  `load_and_merge_zarrs`, `build_valid_indices`, and `Normalizer`: the
  loading/merging/statistics side of the same pipeline this exercise's
  `merge_stores` and `dataset_statistics` mirror in numpy-only form.
- `sim/research_notes/repo_hw3_imitation_learning.md`, sections 2.2-2.4 --
  the researched digest of the real `ZarrEpisodeWriter`/`compute_actions.py`/
  `dataset.py` behavior (measured against the actual course zarr/mujoco
  environment) this exercise's design decisions are grounded in.
