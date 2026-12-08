"""Run the two exploy mjlab adapter tests on the Digit V3 task (ours).

exploy ships four tests for its mjlab adapter. Two of them need an environment, and their fixture
names the task ``Mjlab-Velocity-Flat-Unitree-G1``
(``third_party/exploy/python/exploy/exporter/frameworks/mjlab/tests/conftest.py:55``).
The Agility fork of mjlab has no G1 task, thus the two tests cannot start in this repository.
This file loads the same two test functions and gives them the Digit V3 environment.

The tests need the simulator (about 40 s with a filled Warp kernel cache).
They run only with ``EXPLOY_SIM_TESTS=1``; ``slurms/exploy_export.sh`` sets it.
"""

from __future__ import annotations

import importlib.util
import os
import pathlib

import pytest

UPSTREAM_TESTS = (
    pathlib.Path(__file__).resolve().parents[3]
    / "third_party/exploy/python/exploy/exporter/frameworks/mjlab/tests"
)

pytestmark = pytest.mark.skipif(
    os.environ.get("EXPLOY_SIM_TESTS") != "1", reason="set EXPLOY_SIM_TESTS=1 to run the simulator"
)


def load_upstream(file_name: str, function_name: str):
    spec = importlib.util.spec_from_file_location(
        f"upstream_{file_name[:-3]}", UPSTREAM_TESTS / file_name
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, function_name)


@pytest.fixture(scope="module")
def digit_env():
    import mjlab.tasks  # noqa: F401  (fills the task registry)
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg

    # Same setup as the upstream fixture (conftest.py:57-62), with the Digit V3 task.
    env_cfg = load_env_cfg("Mjlab-Velocity-Flat-Digit-V3", play=True)
    env_cfg.scene.num_envs = 1
    env_cfg.events.pop("encoder_bias", None)
    env = ManagerBasedRlEnv(cfg=env_cfg, device="cpu", render_mode=None)
    env.reset()
    yield env
    env.close()


def test_entity_data_proxy_equals_mjlab_entity_data(digit_env):
    """Each property of the exploy data proxy equals the property of mjlab 1.1.1."""
    load_upstream("test_entity_data.py", "test_entity_data_source_interface")(digit_env)


def test_body_velocity_inputs(digit_env):
    load_upstream("test_inputs.py", "test_add_body_vel")(digit_env)
