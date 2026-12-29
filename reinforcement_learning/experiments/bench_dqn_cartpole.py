"""Launch a grid from a script: the copy of spinup/examples/pytorch/bench_ppo_cartpole.py.

    cd reinforcement_learning
    python -m experiments.bench_dqn_cartpole --cpu 1 --num_runs 3
    python -m experiments.bench_dqn_cartpole --backend slurm

The grid: 2 network sizes x 2 activations x NUM_RUNS seeds.
"""

import argparse

import torch

from experiments.algos import dqn
from experiments.run_utils import ExperimentGrid

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu", type=int, default=1)
    parser.add_argument("--num_runs", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--backend", default="local", choices=["local", "slurm"])
    parser.add_argument("--data_dir", default=None)
    args = parser.parse_args()

    eg = ExperimentGrid(name="dqn-pyt-bench")
    eg.add("env_name", "CartPole-v1", "", True)
    eg.add("seed", [10 * i for i in range(args.num_runs)])
    eg.add("epochs", args.epochs)
    eg.add("steps_per_epoch", 1000)
    eg.add("ac_kwargs:hidden_sizes", [(32,), (64, 64)], "hid")
    eg.add("ac_kwargs:activation", [torch.nn.Tanh, torch.nn.ReLU], "")
    eg.run(dqn, num_cpu=args.cpu, data_dir=args.data_dir, backend=args.backend)
