# ACT on PushT with physical-ai-studio and LeRobot 0.7

This folder answers one question: which success rate does the ACT recipe of physical-ai-studio reach on the PushT benchmark?
We train 16 policies with seeds 0 to 15 and test each policy in 50 episodes.
Each number below comes from [`results/summary.json`](results/summary.json).

## Setup

| Item | Value |
|---|---|
| Library | physical-ai-studio at commit `2812563` (submodule `third_party/physical-ai-studio`): physicalai-train 0.3.0, physicalai 0.4.1.dev57+g9a1420d |
| Versions | LeRobot 0.7.0, torch 2.15.0+cu132, gym_pusht 0.1.8 |
| Recipe | `library/configs/physicalai/act/pusht/default.yaml`: ACT, batch 32, learning rate 1e-5, 70,000 steps, 32-bit floats |
| Data | `lerobot/pusht`: 206 demonstration episodes |
| Benchmark | `library/configs/benchmark/pusht.yaml`: 50 episodes for each policy, 300 steps, start seeds 100000 to 100049 |
| Seeds | 0 to 15, one training run for each seed; [`slurms/physicalai_fit.sh`](../../slurms/physicalai_fit.sh) starts the run under `lightning.seed_everything(seed, workers=True)` |
| Hardware | One node with 4 H200 GPUs, four runs on each GPU; Slurm job 26227497, 8 h 10 min |

The PushT reward is the covered fraction of the target divided by 0.95, clipped to 1.
An episode succeeds when the coverage is more than 0.95 (`gym_pusht/envs/pusht.py:181,257-258`).

## Results

| Measure | Value |
|---|---|
| Successes | 10 of 800 episodes: 1.25 % (Wilson 95 % interval 0.68 to 2.29 %) |
| Successes for each seed | 0, 1 or 2 of 50; mean 1.25 %, 95 % interval of the mean 0.64 to 1.86 % |
| Best reward in an episode, mean | 0.459 |
| GPU memory, peak | 24.1 GiB of 140.4 GiB on each GPU (four runs) |
| GPU use, mean | 32 to 35 % |

All 16 policies see the same 50 start states.
Thus the pooled Wilson interval treats the 800 episodes as independent, which they are not.
The interval across the 16 seeds does not need that assumption.

For comparison, the diffusion policy of [`../diffusion_pusht_rerun/`](../diffusion_pusht_rerun/README.md) succeeds in 33.8 % of 500 episodes after 20,000 steps.
The published diffusion policy `lerobot/diffusion_pusht` succeeds in 63.8 % of the same 500 episodes.

## Rerun

```bash
tools/submit.sh --job-name=act_pusht slurms/physicalai_fit.sh          # 16 seeds, fit, benchmark, ONNX export
python imitation_learning/act_pusht/summarize.py ~/physicalai_runs/act_pusht_JOBID \
    --log "$IMV_LOGS/act_pusht_JOBID.out"                               # writes results/summary.json
python -m pytest -q imitation_learning/act_pusht/tests                  # 2 tests of the summary
```

A short check run: `tools/submit.sh --export=ALL,SEEDS="0 1",MAX_STEPS=900,BENCH_EPISODES=3 slurms/physicalai_fit.sh`.
The header of the Slurm script lists every variable.
