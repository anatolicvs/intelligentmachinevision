# SPDX-License-Identifier: Apache-2.0
import os
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))


@pytest.fixture(scope="session")
def lab():
    """One running cluster for all tests that need it. Mounted ConfigMaps are read again each 2 s."""
    if os.environ.get("K8SLAB_INNER") != "1":
        pytest.skip("needs the namespaces of the lab: bash integrations/ros_k8s/lab.sh test")
    from k8slab.cluster import Lab

    with Lab(sync_s=2.0) as running:
        yield running
