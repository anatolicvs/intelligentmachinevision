"""End-to-end automated pytest suite verifying all integrated research, hardware, perception, agentic, and benchmark modules."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_research_papers_and_digests_present() -> None:
    # The papers and the digests are private material. A copy of the repository without them skips this test.
    if not any((REPO_ROOT / "research").glob("*.pdf")) or not (REPO_ROOT / "third_party" / "_digests").is_dir():
        pytest.skip("needs the private papers (research/*.pdf) and the private digests (third_party/_digests/)")
    expected_pdfs = [
        "metrictrail_2611.07555.pdf",
        "vipe_2508.10934.pdf",
        "spatialclaw_2606.13673.pdf",
        "click3r_2611.12875.pdf",
        "bispectrum_2605.07270.pdf",
        "nvblox_2211.00714.pdf",
        "robolab_2604.09860.pdf",
        "robodojo_2607.04434.pdf",
        "xpolicylab_2608.09892.pdf",
        "nemotron_sigma_2610.02665.pdf",
    ]
    for pdf in expected_pdfs:
        p = REPO_ROOT / "research" / pdf
        assert p.exists() and p.stat().st_size > 100_000, f"Missing or corrupt paper: {p}"
        with p.open("rb") as fh:
            assert fh.read(4) == b"%PDF", f"Invalid PDF header in {p}"

    for digest in (
        "metrictrail.md",
        "rebot-b601-dm.md",
        "SpatialClaw.md",
        "isaac_ros_nvblox.md",
        "nemotron-sigma-vla.md",
        "click3r.md",
        "bispectrum.md",
        "RoboLab.md",
    ):
        dp = REPO_ROOT / "third_party" / "_digests" / digest
        assert dp.exists() and dp.stat().st_size > 1500, f"Missing digest: {dp}"


def test_rebot_b601_dm_kinematics_and_safety_interlock() -> None:
    from hardware.rebot_b601_dm.deploy_bridge import B601SafetySupervisor, ReBotB601PolicyBridge
    from hardware.rebot_b601_dm.kinematics_and_twin import B601_HOME_Q, ReBotB601Twin, inspect_b601_urdf

    meta = inspect_b601_urdf()
    assert meta["arm_dof"] == 6
    assert 4.8 < meta["total_mass_kg"] < 5.1

    twin = ReBotB601Twin()
    q_sol, err_m, ok = twin.solve_ik_6d(np.array([0.36, -0.12, 0.14]), target_approach_dir=np.array([0.0, 0.0, -1.0]))
    assert ok and err_m < 3e-3
    tau = twin.gravity_and_payload_torque(q_sol, payload_kg=1.5)
    assert tau.shape == (6,) and np.all(np.isfinite(tau))

    sup = B601SafetySupervisor(twin)
    sup.reset(B601_HOME_Q)
    cmds_ok, info_ok = sup.compute_safe_mit_commands(q_sol, B601_HOME_Q, np.zeros(6), obs_age_s=0.01)
    assert info_ok["safe"] and len(cmds_ok) == 7 and cmds_ok[0].kp > 0.0

    # Stale telemetry must latch damped gravity hold (`kp == 0`, finite `tau_ff`)
    cmds_fault, info_fault = sup.compute_safe_mit_commands(q_sol, B601_HOME_Q, np.zeros(6), obs_age_s=0.50)
    assert not info_fault["safe"] and info_fault["mode"] == "damped_gravity_hold"
    assert all(c.kp == 0.0 for c in cmds_fault[:6])

    bridge = ReBotB601PolicyBridge(twin)
    obs = bridge.pack_robodojo_obs(B601_HOME_Q, 0.03)
    assert obs["state"]["arm_joint_state"].shape == (6,)


def test_metrictrail_disparity_zero_init_and_soft_prior_ba() -> None:
    from perception.metrictrail_lab import (
        DinoAugmentedPatchifier,
        prepare_metric_disparity,
        run_streaming_ba_sequence,
    )

    depth = torch.full((1, 280, 504), 2.5)
    depth[0, 1, 1] = float("nan")
    disp, mask = prepare_metric_disparity(depth)
    assert disp.shape == (1, 70, 126)
    assert float(mask[0, 0, 0]) == 0.0 and np.isclose(float(disp[0, 0, 0]), 0.4)

    net = DinoAugmentedPatchifier().eval()
    rgb = torch.randn(1, 3, 128, 192)
    with torch.no_grad():
        f0, i0 = net(rgb, use_dino_fusion=False)
        f1, i1 = net(rgb, use_dino_fusion=True)
    assert torch.allclose(f0, f1, atol=0.0) and torch.allclose(i0, i1, atol=0.0)

    mono = run_streaming_ba_sequence("monocular_unconstrained", n_frames=120, seed=3)
    hard = run_streaming_ba_sequence("hard_noisy_depth_pin", n_frames=120, seed=3)
    mt = run_streaming_ba_sequence("metrictrail_soft_prior", n_frames=120, seed=3)
    assert mt.ate_metric_m < mono.ate_metric_m * 0.25
    assert mt.rpe_step_mm < hard.rpe_step_mm


def test_nvblox_weighting_dynamic_decay_and_b601_esdf_planner() -> None:
    from perception.nvblox_lab import run_h1_sensor_weighting_experiment, run_h2_dynamic_modes_experiment

    h1 = run_h1_sensor_weighting_experiment(seed=5)
    assert h1["final_surface_rmse_inverse_square_mm"] < h1["final_surface_rmse_constant_mm"]

    from perception.nvblox_lab import H2_MODES, OCC_CLEAR_S, TSDF_CLEAR_S

    h2 = run_h2_dynamic_modes_experiment()
    for name, r in h2.items():
        for m in H2_MODES:
            assert r["peak_lethal_while_present"][m] > 0, (name, m)  # a present intruder is always lethal
            assert r["fixture_lethal_at_end"][m] > 0, (name, m)  # the fixed box stays in the map
    clear = {name: r["seconds_to_clear_after_leaving"] for name, r in h2.items()}
    # Camera keeps watching: free-space rays clear the static TSDF before the occupancy layer decays.
    assert clear["pass_through_watch"]["static_tsdf"] < clear["pass_through_watch"]["dynamic"] <= OCC_CLEAR_S + 0.1
    # Camera turns away: only the timed TSDF decay (5 Hz, factor 0.95) removes the static ghost.
    assert abs(clear["pass_through_look_away"]["static_tsdf"] - TSDF_CLEAR_S) <= 0.3
    assert clear["pass_through_look_away"]["dynamic"] <= OCC_CLEAR_S + 0.1
    assert clear["pass_through_look_away"]["human_with_static_tsdf"] <= OCC_CLEAR_S + 0.1
    # An intruder that stands still for 3 s (> 2 s freespace reset) turns static in `dynamic` mode, not in people mode.
    assert abs(clear["stand_still_look_away"]["dynamic"] - TSDF_CLEAR_S) <= 0.3
    assert clear["stand_still_look_away"]["human_with_static_tsdf"] <= OCC_CLEAR_S + 0.1


def test_click3r_k0_identity_and_bispectrum_so2_invariance() -> None:
    from perception.click3r_and_bispectrum_lab import Click3RCorrespondenceAdapter, load_upstream_bispectrum

    adapter = Click3RCorrespondenceAdapter(token_dim=128, depth=2, nhead=4).eval()
    toks = torch.randn(2, 64, 128)
    c1, c2 = torch.rand(2, 3, 2), torch.rand(2, 3, 2)
    out = adapter(toks, c1, c2, torch.tensor([False, False]))
    assert torch.equal(out, toks)

    bsp = load_upstream_bispectrum()
    so2 = bsp.SO2onDisk(L=16)
    x = torch.randn(2, 16, 16)
    # Apply circular mask so 90-deg rotation stays strictly inside disk domain
    g = torch.linspace(-1.0, 1.0, 16)
    yy, xx = torch.meshgrid(g, g, indexing="ij")
    x = x * ((xx**2 + yy**2) <= 0.85)
    b0 = so2(x)
    b90 = so2(torch.rot90(x, k=1, dims=(-2, -1)))
    rel_err = float((b0 - b90).abs().max() / (b0.abs().max() + 1e-8))
    assert rel_err < 1e-4
    recon = so2.invert(b0)
    assert recon.shape == (2, 16, 16) and torch.isfinite(recon).all()


def test_spatialclaw_ast_guard_and_stateful_kernel() -> None:
    from agents.spatialclaw_workflow.robotics_kernel import (
        ASTSafetyGuard,
        ASTSafetyViolation,
        SpatialClawRoboticsAgent,
        StatefulRoboticsKernel,
        _build_8_benchmark_scenes,
    )
    from hardware.rebot_b601_dm.kinematics_and_twin import ReBotB601Twin
    from perception.click3r_and_bispectrum_lab import load_upstream_bispectrum

    with pytest.raises(ASTSafetyViolation):
        ASTSafetyGuard.validate("import subprocess\nsubprocess.run(['ls'])")

    twin = ReBotB601Twin()
    so2 = load_upstream_bispectrum().SO2onDisk(L=24)
    sc = _build_8_benchmark_scenes()[-1]  # hardest full adversarial clutter scene S8
    kernel = StatefulRoboticsKernel(sc, twin, so2)
    out = SpatialClawRoboticsAgent().run_episode(kernel, sc)
    assert out["plan"]["safe"] is True
    assert out["plan"]["chosen_id"] == "obj_optimal"


def test_robolab_metrics_and_robodojo_wire_adapter() -> None:
    import numpy as np
    from benchmarks.unified_policy_benchmark import robolab_metrics
    from integrations.robodojo.unified_policy_adapter import UnifiedRoboDojoModel, benchmark_live_robodojo_websocket

    t = np.linspace(0.0, 1.0, 40)
    smooth_ee = np.stack([0.3 * (10 * t**3 - 15 * t**4 + 6 * t**5), np.zeros_like(t), 0.1 * np.ones_like(t)], axis=1)
    jerky_ee = smooth_ee + 0.015 * np.sin(35.0 * t)[:, None]
    isj_smooth = robolab_metrics.compute_ee_isj_from_position(smooth_ee, dt=0.025)
    isj_jerky = robolab_metrics.compute_ee_isj_from_position(jerky_ee, dt=0.025)
    assert isj_smooth < isj_jerky * 0.05

    sparc_val = robolab_metrics.compute_ee_sparc_from_position(smooth_ee, dt=0.025)
    assert np.isfinite(sparc_val) and sparc_val < 0.0

    adapter = UnifiedRoboDojoModel(lambda _obs: np.zeros((4, 7), dtype=np.float32), arm_dim=6, policy_name="TestVLA")
    res = benchmark_live_robodojo_websocket(
        adapter,
        {"instruction": "test", "state": {"arm_joint_state": np.zeros(6, dtype=np.float32)}},
        n_calls=4,
    )
    assert res["chunk_len"] == 4 and res["arm_dim"] == 6 and res["mean_ws_roundtrip_ms"] < 50.0
