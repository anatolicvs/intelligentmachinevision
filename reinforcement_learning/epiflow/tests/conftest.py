def pytest_configure(config):
    config.addinivalue_line("markers", "slow: trains a small network on CPU (about one minute)")
