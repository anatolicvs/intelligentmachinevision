# Repository digest: hw3_imitation_learning (ETH robot-learning course, SO-100/SO-101 arm in MuJoCo)

Research note for the Agile Robots "Senior Robotic Learning Engineer" interview simulation.
Source: `/data/dust/user/oezkanay/src/ethz-course-2026/hw3_imitation_learning` (README.md, `hw3/*.py`,
`scripts/*.py`, `student_eval/run_eval.py`, `so101_gym/assets/*.xml`). Every statement about the code below
was checked against the source; numbers marked "(measured)" were obtained by running the actual MuJoCo
environment from the repo (`mujoco 3.5.0`, `torch 2.14`, `zarr 3.3`) in the course's pixi environment.
The reference solutions in section 3 were executed end-to-end (scripted-expert data -> `compute_actions.py`
-> `train.py` -> `eval.py --headless`), see section 3.6 for the validation log. Nothing here modifies the
homework repo; all experiments ran on a scratchpad copy.

Vocabulary used below: `S` = state dim, `A` = action dim, `H` = chunk size (`--chunk-size`, default 16),
`T` = episode length in control steps (10 Hz), "SR" = success rate.

---

## 1. What this homework teaches (concept map)

The homework is a miniature but complete **behaviour-cloning (BC) production pipeline** with the three
classic failure modes of imitation learning built in as exercises:

```
                     +----------------------+      +--------------------------+
 human teleop  --->  | raw zarr (states,    | ---> | compute_actions.py       |
 (10 Hz, mocap       |  gripper ctrl, ep    |      | a_t = s_{t+1} - s_t      |
  keyboard)          |  boundaries)         |      | per action space         |
                     +----------------------+      +-----------+--------------+
        ^                                                      |
        |  HG-DAgger takeover data                             v
        |  (only human-controlled steps)          +--------------------------+
        |                                         | processed zarr           |
 +------+-------------------+                     |  state_<space>, action_  |
 | dagger_eval.py           |                     |  <space>, action_gripper |
 | policy runs in the       |                     |  + all aux state arrays  |
 | ADVERSARIAL obstacle     |                     +-----------+--------------+
 | distribution, human      |                                 |
 | intervenes, states+      |          --state-keys/--action-keys (with [a:b] slicing)
 | expert ctrl recorded     |                                 v
 +------+-------------------+                     +--------------------------+
        ^                                         | SO100ChunkDataset        |
        |                                         |  Normalizer (mean/std)   |
        |                                         |  valid indices t<=end-H  |
        |                                         |  (s_t, a_{t:t+H})        |
        |                                         +-----------+--------------+
        |                                                     v
        |                                         +--------------------------+
        |                                         | ObstaclePolicy /         |
        |                                         | MultiTaskPolicy (MLP,    |
        |                                         | MSE on H x A chunk)      |
        |                                         +-----------+--------------+
        |                                                     v
        |                                         +--------------------------+
        +---------------------------------------- | eval.py / eval_harness   |
                                                  |  chunk executed open-    |
                                                  |  loop, re-plan every H,  |
                                                  |  success = cube resting  |
                                                  |  in bin, 800-step cap    |
                                                  +--------------------------+
```

Concepts, and where each one lives in the code:

| Concept | Where | One-line takeaway |
|---|---|---|
| Teleoperation as data collection | `scripts/record_teleop_demos.py`, `hw3/teleop_utils.py` | Keyboard nudges a MuJoCo mocap body (1 cm / 10 deg / 0.1 rad jaw per key press); a weld constraint drags the EE. Data is logged at a fixed 10 Hz regardless of operator activity. |
| Chunked, append-only dataset storage | `ZarrEpisodeWriter` (zarr v3, Blosc-zstd, flush every 12 steps) | Episode boundaries are a cumulative `meta/episode_ends` array; discarding an episode truncates arrays back to the last boundary. |
| Delta action spaces | `scripts/compute_actions.py` | Actions are derived offline from consecutive *achieved* states: `ee` (3), `ee_full` (3 + relative-rotation Euler 3), `joints` (5). Gripper action = recorded jaw *command*, absolute. |
| Feature-wise normalization | `hw3/dataset.py::Normalizer` | Per-dimension mean/std with a 1e-6 floor, stored inside the checkpoint; the same object de-normalizes actions at inference. |
| Action chunking | `SO100ChunkDataset`, `BasePolicy.sample_actions` | Predict `H` future actions from `s_t`; execute all `H` open-loop, then re-plan. Reduces compounding error, costs reactivity. |
| MSE regression policy | `ObstaclePolicy` (student TODO) | Unimodal Gaussian likelihood; fine when demonstrations are consistent, averages multimodal behaviour otherwise. |
| Closed-loop evaluation, success criteria | `hw3/eval_utils.py::check_success`, `scripts/eval.py` | Val MSE is not SR. Success = cube *resting on the bin floor* within 5 cm xy (4 cm multicube); up to 800 steps; 100 seeded episodes in the autograder. |
| Distribution shift by design | `SO100SimEnv.obstacle_mode="adversarial"` | Training obstacle x ~ N(0, 1 cm); adversarial: 20 % centre, 40 % +8 cm, 40 % -8 cm (each with 0.5 cm noise). An 8-sigma input shift. |
| Human-gated DAgger | `scripts/dagger_eval.py` | Policy drives; human takes over when it fails; only takeover steps are recorded; data aggregated with the original demos by `compute_actions.py`; retrain. |
| Goal-conditioned multitask IL | `SO100MulticubeSimEnv`, `MultiTaskPolicy` | Three identical cubes + randomized bin slot; goal one-hot and bin position in the state; harder because the same observation prefix must map to different actions depending on the goal. |
| Reproducible, tamper-evident evaluation | `student_eval/run_eval.py` + compiled `eval_harness` | Model code + checkpoint + seed 42 + 100 episodes -> signed `.hwresult`. Model must be reconstructible from default constructor arguments. |

Why this matters for the target role: it is exactly the "collection -> processing -> training -> evaluation
-> targeted re-collection" loop the job description calls a "data-to-model pipeline", at toy scale, with
every coupling between stages exposed (section 5).

---

## 2. Pipeline / architecture as implemented (file paths and signatures)

### 2.1 Scene and simulator (`hw3/sim_env.py`, `so101_gym/assets/*.xml`)

* Arm: `trs_so_arm100/so_arm100_ee.xml`, 6 position actuators (`kp=50`, `dampratio=1`, force range +-3.5),
  joints `("Rotation","Pitch","Elbow","Wrist_Pitch","Wrist_Roll","Jaw")`, jaw range `[-0.174, 1.75]` rad.
  A mocap body `mocap_target` is welded to `ee_site` (`<equality><weld site1="mocap_target_site" site2="ee_site"/>`).
  Base at world `(-0.469, 0.5, 0)`.
* Single-cube obstacle scene `so100_transfer_cube_obstacle_ee.xml` (keyframe `student_start`, measured):
  EE `(-0.231, 0.500, 0.115)`, cube `(-0.23, 0.40, 0.02)` (4 cm cube, free joint `red_box_joint`),
  lower wall body `obstacle` at `(-0.22, 0.45, 0.06)` with half-extents `(0.035, 0.01, 0.06)` (top at z = 0.12),
  upper wall `upper_obstacle` at z = 0.34 with half-height 0.10 (bottom at z = 0.24), bin body at `(-0.2, 0.7, 0.001)`
  with 6 cm half-extent walls and a `bin_center` site at z = 0.02 above the body.
  **The wall stands between the start pose/bin (y >= 0.5) and the cube (y = 0.40)**; the only free corridor at
  the wall's x is the gap 0.12 < z < 0.24, which the fingertips (measured 4.1 cm below `ee_site`) must pass twice.
* Multicube scene `so100_multicube_ee.xml`: cubes `red/green/blue` (free joints `*_box_joint`), keyframe slots at
  `(-0.20, 0.35/0.45/0.55, 0.02)`, bin default `(-0.2, 0.7)` with 4.5 cm half-extents; no obstacle.
* `BaseSO100SimEnv` (dataclass): `control_hz=10.0`, `sim_dt=0.002` -> `substeps=50` (measured). `reset()` =
  `mj_resetDataKeyframe` -> `_apply_scene_reset_randomization()` -> `mj_forward` -> `set_targets(q)` (arm ctrl
  frozen at the keyframe pose) -> mocap pose := current EE pose. `step()` = 50 x `mj_step`. `get_obs()` returns
  `{"joints"(6), "ee"(7 pos+quat wxyz), "ee_pos"(3), "gripper"(1), "cube"(7), "obstacle"(3), "goal_pos"(3)}`;
  the multicube env adds `"cubes"(21)`, `"cubes_xyz"(9)`, `"goal"(3 one-hot)`.
* `SO100SimEnv` randomization (`_apply_scene_reset_randomization`): cube xy += N(0, 0.006);
  `obstacle_mode="train"`: both walls' x += N(0, 0.01); `"adversarial"`: with prob 0.2 centre zone (std 0.01),
  else +-0.08 m shift (std 0.005). Measured over 300 resets: x in [-0.314, -0.126], 18 % / 43 % / 39 % zone split.
  Randomization is applied to `model.body_pos` (walls are static bodies) - a MuJoCo detail: static body positions
  live in `MjModel`, free-joint objects in `MjData.qpos`.
* `SO100MulticubeSimEnv`: `sample_multicube_layout` permutes the 4 slots (3 cube slots + bin slot) with
  `rng.permutation`, adds N(0, 0.006) xy noise and rejection-samples until no axis-aligned overlap
  (`multicube_layout_has_overlap`, cube half 0.02, bin half 0.05). `set_goal(color)` updates the one-hot;
  `get_cube_state()` returns the *goal* cube, so `check_success` works unchanged.
* `use_mocap=False` (chosen automatically when the action keys contain `action_joints`) disables every weld
  (`eq_active0[i]=0`) so position actuators drive the arm directly.

### 2.2 Teleoperation and raw storage (`scripts/record_teleop_demos.py`, `hw3/teleop_utils.py`)

* `BaseCv2TeleopRecorder.run()`: per iteration `cv2.waitKeyEx(1)` -> `_handle_key` -> sleep to pace at
  `dt_ctrl = 0.1 s` -> **if recording, `_record_step()` logs the state *before* the physics step** ->
  50 x `mj_step` -> render 3 cameras (`left_wrist`, `angle`, `top`). Both recorders are instantiated with
  `control_hz=10.0` in `main()`.
* `handle_teleop_key(action_name, data, model, mocap_id, jaw_act_idx)`: `move_*` adds +-0.01 m to
  `data.mocap_pos[mocap_id, axis]`; `rot_*` right-multiplies the mocap quaternion by a 10 deg axis rotation;
  `gripper_open/close` adds +-0.10 to `data.ctrl[jaw]` then clips all ctrl to `actuator_ctrlrange`.
  All modifications are **in place on MuJoCo arrays** (`data.mocap_pos[...] += ...`, `data.ctrl[:] = np.clip(...)`).
* `ZarrEpisodeWriter(path, joint_dim=6, ee_dim=7, cube_dim=7, gripper_dim=1, obstacle_dim=3, flush_every=12)`:
  zarr v3 group, arrays `data/state_joints (N,6) f4`, `data/state_ee (N,7)`, `data/state_cube (N,7)`,
  `data/state_gripper (N,1)`, `data/action_gripper (N,1)`, `data/state_obstacle (N,3)`, `meta/episode_ends (M,) i8`,
  chunks `(12, dim)`, Blosc zstd level 3 shuffle 2. `append(...)` buffers, `flush()` resizes+writes,
  `end_episode()` appends the cumulative length, `discard_episode()` truncates all arrays to the last boundary.
* Single-cube recorder `_record_step()` logs `joints=qpos[6]`, `ee=(site_xpos, mju_mat2Quat(site_xmat))`,
  `cube=qpos[free joint]`, `obstacle=data.xpos[obstacle body]`, `state_gripper=qpos[Jaw]`,
  `action_gripper=data.ctrl[Jaw]`. Reset randomization uses global `np.random` (unseeded) and shifts **only the
  lower wall** (the eval env shifts both walls together; at 1 cm std this is immaterial, but it is a small
  train/eval discrepancy worth knowing).
* Multicube recorder: `MulticubeZarrWriter` adds `state_goal (N,3)`, `goal_pos (N,3)`, `pos_cube_red/green/blue (N,7)`,
  and passes `cube_dim=0` (no `state_cube` array). Goal is chosen with `goal_cube_*` keys *before* recording.
* Output paths: `datasets/raw/single_cube/teleop/<timestamp>/so100_transfer_cube_teleop.zarr`,
  `datasets/raw/multi_cube/teleop/<ts>/so100_multicube_teleop.zarr`, DAgger:
  `datasets/raw/single_cube/dagger/<ts>/so100_transfer_cube_teleop.zarr`.

### 2.3 Action computation (`scripts/compute_actions.py`)

* `load_and_merge_zarrs(zarr_paths) -> dict`: concatenates every `data/*` array over all stores found by
  `sorted(datasets_dir.rglob("*.zarr"))` (so teleop **and** dagger stores are merged automatically), shifts
  `episode_ends`, counts stores whose path contains `"dagger"`.
* `select_action_space(action_space, merged) -> (raw_states, action_label, state_label, sa_suffix)`:
  `ee -> state_ee[:, :3]`, `ee_full -> state_ee (7)`, `joints -> state_joints[:, :5]` (Jaw excluded).
* `compute_actions_for_episodes(states, episode_ranges, action_fn=None) -> (states, actions, episode_ends, keep_idx)`:
  per episode of length L keeps L-1 transitions, `a_t = s_{t+1} - s_t` (default) or
  `_ee_full_delta`: `dpos = p_{t+1} - p_t`, `q_rel = q_{t+1} (x) conj(q_t)`, `deuler = quat_to_euler(q_rel)`.
  Episodes with L < 2 are skipped. `keep_idx` aligns all auxiliary arrays.
* Output `datasets/processed/{single_cube|multi_cube}/processed_{ee_xyz|ee_full|joints}.zarr` with
  `data/state_<suffix>`, `data/action_<suffix>`, `data/action_gripper` (= recorded jaw ctrl at t, trimmed),
  every other raw array trimmed by `keep_idx` (`state_ee` renamed `state_ee_full`, `pos_cube_* -> original_pos_cube_*`),
  and attrs `action_space, action_dim, state_key, action_key, num_episodes, num_dagger_episodes, num_transitions, source_zarrs`.
* Consequence of the naming: `state_ee_xyz` exists **only** for `--action-space ee`; with `joints` the processed
  store contains a 5-dim `state_joints` (the raw 6-dim one is skipped as "already written"), whereas with `ee` it
  contains the raw **6-dim** `state_joints` while `obs_to_state` feeds 5 dims at eval -> use `"state_joints[:5]"`.

### 2.4 Dataset (`hw3/dataset.py`)

```python
@dataclass(frozen=True)
class Normalizer:                       # mean/std per feature, std floored at 1e-6
    state_mean, state_std, action_mean, action_std: np.ndarray
    @classmethod
    def from_data(cls, states, actions) -> "Normalizer"
    def normalize_state(self, state), normalize_action(self, action), denormalize_action(self, action)

def _parse_key_spec(spec: str) -> tuple[str, slice]          # "state_cube[:3]" -> ("state_cube", slice(None,3))
def load_zarr(zarr_path, state_keys=None, action_keys=None) -> (states (N,S) f32, actions (N,A) f32, episode_ends (M,) i64)
def load_and_merge_zarrs(zarr_paths, state_keys=None, action_keys=None) -> same, episode_ends shifted
def build_valid_indices(episode_ends, chunk_size) -> np.ndarray   # for [start,end): start ... end-H inclusive
class SO100ChunkDataset(Dataset):       # __getitem__ -> (state (S,) f32 normalized, action_chunk (H,A) f32 normalized)
```
`build_valid_indices([5, 8, 30], H=4)` -> `[0, 1, 8, ..., 26]` (measured): the 3-step middle episode is dropped
entirely, and each episode contributes `L - H + 1` samples. Every array is a NumPy array in RAM; normalization
happens per sample in `__getitem__` (cheap: a few floats).

### 2.5 Models (`hw3/model.py`)

```python
class BasePolicy(nn.Module, abc):  __init__(state_dim, action_dim, chunk_size)
    compute_loss(state (B,S), action_chunk (B,H,A)) -> scalar
    sample_actions(state (B,S)) -> (B,H,A)
class ObstaclePolicy(BasePolicy)   # TODO: MLP -> flat H*A -> view(B,H,A), MSE
class MultiTaskPolicy(BasePolicy)  # TODO: goal-conditioned variant
def build_policy(policy_type, *, state_dim, action_dim, chunk_size, d_model, depth) -> BasePolicy
```
`eval_utils.load_checkpoint` calls `build_policy(policy_type, state_dim=..., action_dim=..., chunk_size=...,
d_model=ckpt.get("d_model", 128), depth=ckpt.get("depth", 2))` - so `build_policy` **must accept `chunk_size`,
`d_model`, `depth`**, and unless `train.py` writes `d_model`/`depth` into the checkpoint, the architecture must
match those defaults. The README additionally requires the class *default constructor arguments* to equal the
trained configuration because the compiled autograder harness may construct the class directly.

### 2.6 Training (`scripts/train.py`)

Harness: argparse (`--zarr`, `--policy {obstacle,multitask}`, `--chunk-size 16`, `--state-keys`, `--action-keys`,
`--seed 42`), `Normalizer.from_data` over **all** transitions, `SO100ChunkDataset`, `random_split` 90/10 with a seeded
generator, `DataLoader(num_workers=0)`, checkpoint dict with `model_state_dict`, `normalizer`, `chunk_size`,
`policy_type`, `state_keys`, `action_keys`, `state_dim`, `action_dim`, `val_loss`, saved on every new best val
loss to `checkpoints/{single_cube|multi_cube}/best_model_<space>_<policy>[_dagger<N>ep].pt`.
Student TODOs: hyperparameters, `train_one_epoch`, `evaluate`, optimizer + scheduler, `build_policy` kwargs.
**Harness bug to know about:** `main()` reads `args.extra_zarr` but the parser never defines `--extra-zarr`;
running the file unmodified raises `AttributeError`. The reference solution adds the flag.

### 2.7 Evaluation (`hw3/eval_utils.py`, `scripts/eval.py`, `student_eval/run_eval.py`)

* `ZARR_KEY_TO_OBS` maps every state key to an extractor over the obs dict (e.g. `original_pos_cube_green ->
  obs["cubes"][7:14]`); `obs_to_state(obs, state_keys)` applies the same `[a:b]` slices as training and trims
  `state_joints` to 5. `infer_action_chunk(model, normalizer, obs, state_keys, device)`: normalize ->
  `torch.no_grad(): model.sample_actions(state[None])` -> de-normalize row by row -> `(H, A)` NumPy.
* `apply_action(env, action, action_keys)` walks the action vector in key order, re-expands sliced keys with zeros,
  and applies **deltas to the command, not to the state**: `mocap_pos += d` (`action_ee_xyz`),
  `mocap_pos += d[:3]; mocap_quat = euler_to_quat(d[3:6]) (x) mocap_quat` (`action_ee_full`, consistent with the
  left-multiplied relative rotation used offline), `ctrl[:5] += d` (`action_joints`), and `set_gripper(a)` as an
  **absolute** jaw target (`action_gripper`).
* `run_episode`: `reset` -> loop while `step < max_steps (800)`: if the queue is empty, infer a chunk and push all
  `H` actions; pop one; `apply_action`; `env.step()`; `check_success` (immediate success return); out-of-bounds
  check (`z < -0.01` or `x` outside `[-0.6, 0.6]` or `y` outside `[0.1, 1.1]` -> failure). There is **no temporal
  ensembling and no early re-planning**: each chunk runs open-loop for `H` control steps (1.6 s at H = 16).
* `check_success(env, xy_thresh=0.05, z_thresh=0.04)`: goal cube within `xy_thresh` of the `bin_center` site in
  both axes (0.04 in multicube) **and** `0 < z < 0.04`; since the cube centre rests at z ~ 0.02 on the bin floor and
  a cube held in the open air is higher, "held above the bin" never counts. `check_wrong_cube_in_bin` is reported
  in `eval.py` as a warning; how the compiled harness scores it is not visible (unverified).
* CLI: `scripts/eval.py --checkpoint ... [--headless] [--num-episodes N] [--max-steps 800] [--seed S]
  [--adversarial-obstacle] [--multicube --goal-cube {red,green,blue,all} --no-shuffle]`. Note the README says
  `--adversarial`; the actual flag is `--adversarial-obstacle`. `--goal-cube all` cycles colours in order.
* `student_eval/run_eval.py --exercise {1,2,3} --checkpoint ex{N}.pt` imports the compiled `eval_harness`
  (`.so`, x86_64 Linux and arm64 macOS builds ship) and runs 100 headless episodes with seed 42, writing a signed
  `ex{N}_result.hwresult`. Exercise 2 = "Single-Cube Obstacle (adversarial)", exercise 3 = multicube.

### 2.8 DAgger loop (`scripts/dagger_eval.py`)

`run_dagger_episode(env, model, normalizer, state_keys, action_keys, device, writer, key_to_action, *,
max_steps=500, ...) -> (success, n_takeover_steps, aborted, replay)`; the env is always constructed with
`obstacle_mode="adversarial"`. Per step: read key -> `record` toggles `human_control` (clears the queued policy
actions, marks the episode as recorded) -> if human: log `(joints, ee, cube, gripper, jaw ctrl, obstacle)` **before**
the step (identical schema to teleop) and apply the pressed movement key; else: pop/apply a policy action ->
`env.step()` -> success check. Under human control, success starts a 1.7 s (17-step) grace period so the last chunk
is not truncated; under policy control success terminates immediately. `reset` key discards the takeover data and
**replays the same scenario** by restoring `env.rng.bit_generator.state`; Enter skips; Escape discards and quits.
`writer.end_episode()` is called only for episodes that contain takeover data. The next `compute_actions.py` run
merges `teleop/` and `dagger/` stores and records `num_dagger_episodes`, which `train.py` puts in the checkpoint name.

This is **human-gated DAgger (HG-DAgger, Kelly et al. 2019)** rather than Ross et al.'s beta-mixture: the learner
drives, the expert intervenes when it judges the state unsafe/off-distribution, and only intervention segments are
aggregated. Compared with vanilla DAgger it needs no expert labels on every visited state, but the aggregated data
is biased toward recovery behaviour from wherever the human happened to intervene.

