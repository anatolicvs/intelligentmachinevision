# SPDX-License-Identifier: Apache-2.0
"""A small policy that lives inside MLflow: train, log each epoch, store the model, register it, load it again.

    MLFLOW_TRACKING_URI=http://127.0.0.1:5050 ${IMV_MLFLOW:-$IMV_DATA/mlflow}/venv/bin/python -m integrations.mlflow_tracking.example_model

Behavior cloning in one line of physics: a cart at position x with speed v, and an expert force u = -2 x - 3 v. The
learner sees noisy pairs (x, v) -> u and fits the two gains with gradient descent. It runs on a CPU in seconds.
Use this pattern for a model of a few megabytes. Large weights go to the Hugging Face Hub, see README.md.
"""

from __future__ import annotations

import mlflow
import numpy as np
from mlflow.models import infer_signature

NAME = "cart-gains"
EXPERT = np.array([-2.0, -3.0])


class LinearPolicy(mlflow.pyfunc.PythonModel):
    def __init__(self, gains: np.ndarray):
        self.gains = gains

    def predict(self, context, model_input: np.ndarray, params=None) -> np.ndarray:
        return np.asarray(model_input) @ self.gains


def train(lr: float = 0.3, epochs: int = 40, seed: int = 0) -> tuple[str, str]:
    """Returns the run id and the version number in the registry."""
    rng = np.random.default_rng(seed)
    states = rng.normal(size=(512, 2)).astype(np.float64)
    forces = states @ EXPERT + rng.normal(scale=0.1, size=512)
    fit, held = slice(0, 384), slice(384, 512)
    mlflow.set_experiment("mlflow_tracking_example")
    with mlflow.start_run(run_name=f"lr{lr}_seed{seed}") as run:
        mlflow.log_params({"lr": lr, "epochs": epochs, "seed": seed})
        mlflow.log_input(mlflow.data.from_numpy(states[fit], targets=forces[fit], name="cart-expert"), context="training")
        gains = np.zeros(2)
        for epoch in range(epochs):
            error = states[fit] @ gains - forces[fit]
            gains -= lr * states[fit].T @ error / len(error)
            mlflow.log_metrics({"train/mse": float(np.mean(error**2)),
                                "eval/mse": float(np.mean((states[held] @ gains - forces[held]) ** 2))}, step=epoch)
        info = mlflow.pyfunc.log_model(name="policy", python_model=LinearPolicy(gains),
                                       signature=infer_signature(states[held], states[held] @ gains), input_example=states[held][:2],
                                       pip_requirements=[f"mlflow=={mlflow.__version__}", f"numpy=={np.__version__}"])
        version = mlflow.register_model(info.model_uri, NAME).version
    mlflow.MlflowClient().set_registered_model_alias(NAME, "best", version)
    return run.info.run_id, str(version)


if __name__ == "__main__":
    run_id, version = train()
    policy = mlflow.pyfunc.load_model(f"models:/{NAME}@best")
    print(f"run {run_id}, {NAME} version {version}")
    print(f"force at x = 1, v = 0: {policy.predict(np.array([[1.0, 0.0]]))[0]:.3f} (expert {EXPERT[0]:.1f})")
