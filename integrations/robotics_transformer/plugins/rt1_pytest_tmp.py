"""pytest plugin (ours): move the hard-coded save folder of one upstream RT-1 test out of /tmp.

third_party/robotics_transformer/sequence_agent_test_set_up.py:140 saves a policy to '/tmp/unittest/policy/0'.
On a shared node another user can own that folder, and the files stay there. This plugin wraps the tf_agents
PolicySaver.save method and replaces the prefix '/tmp/unittest' with $RT1_TEST_TMP/unittest.
The test logic does not change. Load it with: PYTHONPATH=THIS_FOLDER python -m pytest -p rt1_pytest_tmp
"""

import os

_PREFIX = "/tmp/unittest"


def pytest_configure(config):
    del config
    target = os.environ.get("RT1_TEST_TMP")
    if not target:
        raise RuntimeError("Set RT1_TEST_TMP to a writable folder.")
    try:
        from tf_agents.policies import policy_saver
    except ImportError:
        return  # tf_agents does not import here: the collection errors then show in the test report.
    original_save = policy_saver.PolicySaver.save

    def save(self, export_dir, *args, **kwargs):
        if isinstance(export_dir, str) and export_dir.startswith(_PREFIX):
            export_dir = os.path.join(target, "unittest", export_dir[len(_PREFIX):].lstrip("/"))
        return original_save(self, export_dir, *args, **kwargs)

    policy_saver.PolicySaver.save = save
