"""pytest settings of the RLlib lesson tests (ours)."""


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: builds the MuJoCo SO-101 scene (about 10 s)")
