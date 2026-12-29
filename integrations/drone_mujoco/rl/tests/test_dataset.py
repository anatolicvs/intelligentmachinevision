"""Consistency of the offline-dataset collector (rl/dataset.py).

    python -m pytest -q integrations/drone_mujoco/rl/tests/test_dataset.py
"""

import numpy as np
import pytest

from integrations.drone_mujoco.rl.dataset import collect


@pytest.mark.parametrize("source,sigma", [("pid", 0.2), ("random", 1.0)])
def test_collected_transitions_are_consistent(source, sigma):
    n_envs, steps = 8, 2400
    d = collect((source, sigma, steps, None, 7, n_envs))
    assert len(d["reward"]) == steps
    obs = d["obs"].reshape(-1, n_envs, d["obs"].shape[-1])
    nxt = d["next_obs"].reshape(obs.shape)
    done = (d["terminal"] | d["timeout"]).reshape(-1, n_envs)
    h, h_obs = d["h"].reshape(-1, n_envs), d["h_obs"].reshape(-1, n_envs)
    ep = d["episode"].reshape(-1, n_envs)
    cont = ~done[:-1]
    np.testing.assert_array_equal(nxt[:-1][cont], obs[1:][cont])  # next_obs = following obs in the episode
    np.testing.assert_allclose(h[:-1][cont], h_obs[1:][cont])
    np.testing.assert_array_equal(ep[:-1][cont], ep[1:][cont])
    assert np.all(ep[1:][~cont] != ep[:-1][~cont])  # a new id after every end
    ev = d["event"]
    np.testing.assert_array_equal(d["h"] < 0, ev == 3)  # h < 0 exactly on contact
    np.testing.assert_array_equal(d["cost"] > 0, np.isin(ev, [3, 4, 5]))
    np.testing.assert_array_equal(d["terminal"], np.isin(ev, [2, 3, 4, 5]))
    assert not np.any(d["terminal"] & d["timeout"])
    assert np.all(np.abs(d["action"]) <= 1.0)
    if source == "random":
        assert d["cost"].sum() > 0
