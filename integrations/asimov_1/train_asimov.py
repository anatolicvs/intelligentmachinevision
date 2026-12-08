"""Train the Asimov 1 velocity task with the mjlab command line.

Run from the repository root with a Python that has mjlab 1.6.1 (the Slurm script builds it):

    python -m integrations.asimov_1.train_asimov Mjlab-Velocity-Flat-Asimov-1 \\
        --env.scene.num-envs 4096 --agent.max-iterations 1500 --agent.logger tensorboard

The import of `mjlab_task` registers the task. Then mjlab's own `train` entry point runs.
"""

from integrations.asimov_1 import mjlab_task  # noqa: F401  (registers the task)
from mjlab.scripts.train import main

if __name__ == "__main__":
    main()
