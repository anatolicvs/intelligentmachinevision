"""Statistics of report.py on synthetic evaluation files.

    python -m pytest -q integrations/drone_mujoco/rl/tests/test_report.py
"""

import numpy as np
import pytest

from integrations.drone_mujoco.rl import report as R


def _ev(success: list) -> dict:
    eps = [{"episode": i, "success": bool(s), "gates": 3 if s else 1, "crash": "" if s else "contact",
            "time_s": 3.0 if s else 1.0, "mean_wind_ms": 1.5, "latency_s": 0.01} for i, s in enumerate(success)]
    return {"episodes": eps, "summary": {"outcomes": {"finish": sum(success), "contact": len(success) - sum(success)}}}


def test_arm_table_and_paired_difference():
    rng = np.random.default_rng(0)
    evals = {"pid": _ev(list(rng.uniform(size=100) < 0.4))}
    for s in range(3):
        evals[f"AB_s{s}_final"] = _ev(list(rng.uniform(size=100) < 0.8))
    table = R.arm_table(evals)
    assert set(table) == {"PID baseline", "A then B"}
    ab = table["A then B"]["success"]
    assert ab["n"] == 300 and len(ab["per_seed"]) == 3
    assert ab["t95"][0] < ab["mean"] < ab["t95"][1]
    assert ab["pooled_wilson95"][0] < ab["mean"] < ab["pooled_wilson95"][1]
    d = R.paired_difference(evals, "PID baseline", "A then B")
    assert d["difference"] == pytest.approx(ab["mean"] - table["PID baseline"]["success"]["mean"])
    assert d["bootstrap95"][0] < d["difference"] < d["bootstrap95"][1]
    assert R.paired_difference(evals, "PID baseline", "B from scratch")["difference"] is None
    rows = R.by_condition(evals, "PID baseline", "mean_wind_ms", [0, 1, 2, 3.01])
    assert [r["n"] for r in rows] == [0, 100, 0]
