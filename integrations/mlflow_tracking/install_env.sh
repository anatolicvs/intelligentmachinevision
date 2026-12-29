#!/usr/bin/env bash
# Builds the MLflow environment outside the repository: $IMV_DATA/mlflow/venv (Python 3.12, MLflow 3.19.0, TensorBoard).
# Run it one time from the repository root: bash integrations/mlflow_tracking/install_env.sh
set -euo pipefail
REPO=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
ROOT=${IMV_MLFLOW:-$IMV_DATA/mlflow}
mkdir -p "$ROOT"
chmod 700 "$ROOT"   # the job stamps hold code changes that are not published
export UV_CACHE_DIR=${UV_CACHE_DIR:-$ROOT/uv_cache} UV_PYTHON_INSTALL_DIR=$ROOT/uv_python UV_PROJECT_ENVIRONMENT=$ROOT/venv
env -u PYTHONPATH pixi exec uv sync --frozen --python 3.12 --project "$REPO/integrations/mlflow_tracking/env"
"$ROOT/venv/bin/mlflow" --version
