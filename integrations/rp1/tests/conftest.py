"""Test setup of the RP1 integration (ours): import path and skip rules for absent inputs."""

import pathlib
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.dont_write_bytecode = True

import rp1_common as rc  # noqa: E402


def pytest_collection_modifyitems(config, items):
    """Skip a test if the files it reads are not on this machine."""
    no_model = pytest.mark.skip(reason=f"model files missing: {rc.DESCRIPTION_DIR}")
    no_config = pytest.mark.skip(reason=f"deploy config missing: {rc.INFERENCE_DIR}")
    have_model = (rc.DESCRIPTION_DIR / "mjcf" / "robot.xml").is_file()
    have_config = rc.deploy_config_path("rp1_24dof").is_file()
    for item in items:
        if "needs_model" in item.keywords and not have_model:
            item.add_marker(no_model)
        if "needs_config" in item.keywords and not have_config:
            item.add_marker(no_config)


def pytest_configure(config):
    config.addinivalue_line("markers", "needs_model: reads third_party/rp1_description")
    config.addinivalue_line("markers", "needs_config: reads the roboparty_inference clone")


@pytest.fixture(scope="session")
def cfg24():
    return rc.load_deploy_config("rp1_24dof")


@pytest.fixture(scope="session")
def cfg28():
    return rc.load_deploy_config("rp1")
