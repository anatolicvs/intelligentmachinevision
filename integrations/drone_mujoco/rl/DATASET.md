# X2 gate course: offline dataset

File: `$IMV_DATA/drone_mujoco/offline/x2_gates_mixed.hdf5` (HDF5, gzip level 4).
SHA-256: `d10bcb0162daaf0bbc0850265d3ada987b4c7733d7435d8108794347f0db2023`.
Builder: `integrations/drone_mujoco/rl/dataset.py`. Environment: `x2_gate_env.py`, stage `randomized`.

## Content

Every episode has a random rotated track and a random condition.
The condition sets mass, inertia, thrust, motor lag, rotor drag and latency.
It also sets the mean wind, the Dryden turbulence and the sensor noise. Ranges: `EnvConfig` in `x2_gate_env.py`.
The PPO source is `PPO stage A, seed 0, 50M steps (Slurm job 26187208)` (checkpoint SHA-256 `e5a3bb500589122a`).
Stage A trained it with nominal dynamics on the fixed track. Thus it often crashes in this condition.
The PID source is the cascade PID baseline `pid_baseline.py`.
Noise: Gaussian noise with the standard deviation sigma on each action, then a clip to [-1, 1].

| Source | Sigma | Transitions |
|---|---|---|
| ppo | 0.0 | 150,000 |
| ppo | 0.1 | 150,000 |
| ppo | 0.2 | 150,000 |
| ppo | 0.4 | 150,000 |
| pid | 0.0 | 100,000 |
| pid | 0.2 | 100,000 |
| random | uniform in [-1, 1] | 200,000 |

| Source | Transitions | Episodes | Finish | Contact | Missed gate | Out of bounds | Mean reward |
|---|---|---|---|---|---|---|---|
| ppo | 600,000 | 14,406 | 2,007 | 11,460 | 559 | 0 | 0.058 |
| pid | 200,000 | 1,526 | 572 | 748 | 80 | 1 | 0.056 |
| random | 200,000 | 3,911 | 14 | 231 | 627 | 2,915 | -0.212 |

Total: 1,000,000 transitions in 19,843 episodes.
Cost steps: 16,621. Steps with h < 0: 12,439.
Contact steps with h < 0: 12,439 of 12,439.

## Fields

| Field | Shape, type | Meaning |
|---|---|---|
| `obs` | (N, 46) float32 | Observation before the step. Layout: `OBS_LAYOUT` in `export.py`. |
| `action` | (N, 4) float32 | Action in [-1, 1]: collective thrust and body rates (CTBR) |
| `reward` | (N,) float32 | Reward of the environment |
| `cost` | (N,) float32 | 1 on a crash step (contact, missed gate, out of bounds), else 0 |
| `next_obs` | (N, 46) float32 | Observation after the step. At the end of an episode: its last observation. |
| `terminal` | (N,) bool | Crash or finish |
| `timeout` | (N,) bool | Time limit of 15 s |
| `h` | (N,) float32 | Signed distance (m) after the step. h < 0 means contact. |
| `h_obs` | (N,) float32 | Signed distance (m) before the step |
| `event` | (N,) int8 | 0 none, 1 gate passed, 2 finish, 3 contact, 4 missed gate, 5 out of bounds |
| `episode` | (N,) int32 | Episode id, unique in the file |
| `source` | (N,) int8 | 0 PPO, 1 PID, 2 random |
| `noise_sigma` | (N,) float32 | Sigma of the action noise |

h is the smallest `mujoco.mj_geomDistance` between an X2 collision geom and a gate or floor geom.
The search stops at 5 m. Thus h is at most 5.
The transitions of one episode are not contiguous. Sort by `episode` to get the episodes.
As in training, 25 % of the episodes start in front of gate 2, gate 3 or the finish.
Each collection chunk stops after a fixed number of steps.
Thus the last episode of each vehicle in a chunk ends without `terminal` and without `timeout`.
Its `next_obs` values stay valid for TD targets.

## Read it

```python
import os

import h5py

path = os.path.expandvars("$IMV_DATA/drone_mujoco/offline/x2_gates_mixed.hdf5")
with h5py.File(path, "r") as f:
    obs, act, h = f["obs"][:], f["action"][:], f["h"][:]
```

## License

We generated all transitions in simulation with the Skydio X2 model of MuJoCo Menagerie (Apache-2.0).
The data holds no third-party data.
