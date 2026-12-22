# Run the repository in a GitHub Codespace (`.devcontainer/`)

## Overview

A Codespace is a Linux computer of GitHub with this repository already cloned.
It opens VS Code in your browser, with a terminal.
The two files in this folder tell the Codespace what to install.
After the setup, you can change a notebook, run its tests and run the lessons that need no GPU.

Open one here: [new Codespace](https://codespaces.new/anatolicvs/intelligentmachinevision?quickstart=1).
Your running and stopped Codespaces are on https://github.com/codespaces.

<p align="center">
  <img src="assets/flow_devc-codespace.png" alt="The codespaces.new link starts the image devcontainers/python 3.12. setup.sh installs pixi, then the notebook environment. Then marimo edit NOTEBOOK.py serves a notebook on port 2718, and pixi run --frozen TASK runs a lesson; the lesson environment installs on first use." width="650">
</p>

*Read from left to right; after the setup, the Codespace opens a notebook or runs a lesson task.*

## Core Architecture

| File | What it sets |
|---|---|
| [`devcontainer.json`](devcontainer.json) | The image `mcr.microsoft.com/devcontainers/python:1-3.12-bookworm`, the setup command, port 2718 for marimo, two VS Code extensions. |
| [`setup.sh`](setup.sh) | Installs pixi 0.83.0, the version that wrote `pixi.lock`. Then it runs [`interactive_math/install_env.sh`](../interactive_math/install_env.sh), which builds the notebook environment in `$IMV_DATA/interactive_math/venv`. Last, it adds both to `PATH` in `~/.bashrc`. |

| Item | Value in the Codespace |
|---|---|
| Repository folder | `/workspaces/intelligentmachinevision` |
| `IMV_DATA` | `$HOME/imv_data`, the default of [`tools/env.sh`](../tools/env.sh): environments and large files, outside git |
| Notebook environment | `$IMV_DATA/interactive_math/venv`, first on `PATH` in a new terminal: `python` and `marimo` come from it |
| Lesson environments | `.pixi/envs/NAME` in the repository folder, made by the first `pixi run` of a task |

| Limit | What it means |
|---|---|
| No GPU | The training scripts in [`slurms/`](../slurms/) do not run here. |
| Small machine | The default machine has 2 CPU cores. A CPU lesson runs, a long training run is slow. |
| Large default environment | The default pixi environment holds torch. Its first `pixi run` downloads several GB. |
| Your quota | GitHub bills Codespace hours above the free monthly quota of your account. Stop the Codespace when you finish. |

## Prerequisites

A GitHub account. Nothing else.

## Quickstart

1. Open the link [new Codespace](https://codespaces.new/anatolicvs/intelligentmachinevision?quickstart=1). Click **Create codespace**.
2. Wait until the terminal shows the line `[setup] done`. Then open a new terminal: it has `marimo` and `pixi` on `PATH`.
3. Open a notebook in the editor of marimo:

   ```bash
   cd /workspaces/intelligentmachinevision
   marimo edit interactive_math/robotics/06_kalman_1d.py --headless --port 2718
   ```

   VS Code forwards port 2718 and opens the page. marimo prints the address with its access token.
4. Run the tests of the notebook:

   ```bash
   cd /workspaces/intelligentmachinevision
   python -m pytest -q interactive_math/robotics/06_kalman_1d.py
   ```

5. Fetch the one submodule that the lessons of `fundamentals/` read. A Codespace clones no submodule.

   ```bash
   cd /workspaces/intelligentmachinevision
   git submodule update --init --depth 1 third_party/pora-exercises
   ```

6. Run the lessons without a GPU. The first `pixi run` builds the environment `pora` (11 GB).

   ```bash
   cd /workspaces/intelligentmachinevision
   pixi run --frozen -e pora fund-test
   pixi run --frozen -e pora mr-status
   ```

## API/Interface

| Setting | Where | Default |
|---|---|---|
| `PIXI_VERSION` | environment variable of `setup.sh` | `0.83.0`. pixi 0.63.2 cannot read `pixi.lock` (lock format 7). |
| `IMV_DATA` | environment variable, read by `tools/env.sh` | `$HOME/imv_data` |
| Port of marimo | `forwardPorts` in `devcontainer.json` | `2718` |

The same setup works on your own computer with Docker.
Open the repository folder in VS Code with the Dev Containers extension. VS Code then builds the same container.

## Verification

On 2026-12-08 we ran `setup.sh` in the image `mcr.microsoft.com/devcontainers/python:1-3.12-bookworm` with podman 5.8.2.
The test copied the files that the setup reads into the container.

| Check | Result |
|---|---|
| Time of `setup.sh` | 90 s and 65 s in two runs |
| `pixi --version` | `pixi 0.83.0` |
| `which python marimo pixi` in a new interactive shell | all three from `$HOME/imv_data/interactive_math/venv/bin` and `$HOME/.pixi/bin` |
| Versions in the notebook environment | marimo 0.26.0, wigglystuff 0.6.2 |
| `python -m pytest -q interactive_math/robotics/06_kalman_1d.py` | `6 passed` |
| `python interactive_math/robotics/06_kalman_1d.py` | exit status 0 |
| `marimo edit ... --headless --port 2718`, then an HTTP request to port 2718 | status 303: marimo sends the browser to its login with the token |

The container test ran as `root`, with `HOME=/root/home` and `TAR_OPTIONS=--no-same-owner`, because the podman host has no sub-user id range for the user `vscode`.
A Codespace needs neither setting.

| Check | Result |
|---|---|
| Build of the environment `pora` by the first `pixi run --frozen -e pora` in the container | 261 s, 11 GB |
| `pixi run --frozen -e pora mr-status` in the container | the table of open functions of each sheet |
| `fund-test` in a copy of the public repository with the submodule `third_party/pora-exercises`, same locked environment | `406 passed, 36 skipped` in 258 s |
| `fund-test` without the submodule | stops: `ImportError: PoRA ch14/slam_utils.py is missing` |
