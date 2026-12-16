# SPDX-License-Identifier: Apache-2.0
"""CPU unit, ONNX export, mock-engine and roofline tests for integrations/policy_api/edge."""

from __future__ import annotations

import json
import pathlib
import types

import numpy as np
import pytest

from integrations.policy_api import schema
from integrations.policy_api.edge import bench, common, export, preprocess, roofline, trt_engine


def test_pixel_values_shape_dtype_and_normalization():
    rgb = np.full((360, 640, 3), [128, 64, 192], dtype=np.uint8)
    out = common.pixel_values(rgb)
    assert out.shape == (3, common.IMAGE_SIZE, common.IMAGE_SIZE)
    assert out.dtype == np.float32
    assert out.flags["C_CONTIGUOUS"]
    expected = (np.array([128, 64, 192], np.float32) / 255.0 - common.MEAN) / common.STD
    for ch in range(3):
        np.testing.assert_allclose(out[ch], expected[ch], atol=1e-5)


def test_cosine_rows_exact_and_zero_safe():
    a = np.array([[[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.0]]], dtype=np.float32)
    b = np.array([[[3.0, 0.0, 0.0], [0.0, -5.0, 0.0], [1.0, 0.0, 0.0]]], dtype=np.float32)
    c = common.cosine_rows(a, b)
    assert c.shape == (3,)
    assert c[0] == pytest.approx(1.0)
    assert c[1] == pytest.approx(-1.0)
    assert c[2] == pytest.approx(0.0)


@pytest.mark.parametrize("a,b", [
    ([0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 10.0]),
    ([10.0, 20.0, 110.0, 120.0], [60.0, 20.0, 160.0, 120.0]),
    ([0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]),
])
def test_box_iou_matches_top_level_schema_iou(a, b):
    assert common.box_iou(a, b) == pytest.approx(schema.iou(a, b))


def test_box_iou_none_semantics():
    assert common.box_iou(None, None) == 1.0
    assert common.box_iou([0.0, 0.0, 10.0, 10.0], None) == 0.0
    assert common.box_iou(None, [0.0, 0.0, 10.0, 10.0]) == 0.0


def test_percentiles_and_frame_age_ms():
    vals = [10.0, 20.0, 30.0, 40.0, 50.0]
    p = common.percentiles(vals)
    assert p["n"] == 5
    assert p["p50_ms"] == pytest.approx(30.0)
    assert p["min_ms"] == pytest.approx(10.0)
    assert p["mean_ms"] == pytest.approx(30.0)
    assert common.frame_age_ms(1, 5.0, fps=30.0) == pytest.approx(5.0)
    assert common.frame_age_ms(31, 5.0, fps=30.0) == pytest.approx(1005.0)
    assert common.finite(1.5) == 1.5
    assert common.finite(float("nan")) is None
    assert common.finite(float("inf")) is None


def test_bt601_yuv_to_rgb_matrix_endpoints():
    m = preprocess.yuv_to_rgb_matrix()
    # Limited-range BT.601: black is (Y=16, U=128, V=128), white is (Y=235, U=128, V=128).
    black = m @ np.array([16.0 - 16.0, 128.0 - 128.0, 128.0 - 128.0], dtype=np.float32)
    white = m @ np.array([235.0 - 16.0, 128.0 - 128.0, 128.0 - 128.0], dtype=np.float32)
    np.testing.assert_allclose(black, [0.0, 0.0, 0.0], atol=1e-5)
    np.testing.assert_allclose(white, [255.0, 255.0, 255.0], atol=1.0)


def test_onnx_export_summary_and_ort_parity_cpu(tmp_path: pathlib.Path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")

    class TinyVision(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 8, kernel_size=4, stride=4)
            self.proj = torch.nn.Linear(8, 16)

        def forward(self, pixel_values):
            h = torch.relu(self.conv(pixel_values))          # B x 8 x 4 x 4
            tokens = h.flatten(2).transpose(1, 2)            # B x 16 x 8
            return self.proj(tokens)                         # B x 16 x 16

    torch.manual_seed(0)
    mod = TinyVision().eval()
    sample = torch.randn(1, 3, 16, 16)
    onnx_path = tmp_path / "tiny.onnx"
    info = export.export_fp32(mod, onnx_path, sample)
    assert info["exporter"] in ("dynamo", "torchscript")
    assert onnx_path.exists()

    summary = export.onnx_summary(onnx_path)
    assert summary["bytes"] > 0
    assert summary["nodes"] >= 2
    assert summary["quantize_linear"] == 0

    # Verify dynamic batch works at B=3 and matches PyTorch numerically on ORT CPU.
    x3 = torch.randn(3, 3, 16, 16)
    with torch.no_grad():
        ref = mod(x3).numpy()
    chk = export.ort_check(onnx_path, x3.numpy(), ref)
    assert chk["frames"] == 3
    assert chk["cosine_min"] > 0.99999
    assert chk["max_abs_diff"] < 1e-4

    # Verify roofline FLOPs analyzer on the exported ONNX graph matches hand calculation.
    # Conv: B=1, C_out=8, H_out=4, W_out=4, C_in=3, kH=4, kW=4 -> 2 * (8*4*4) * (3*4*4) = 12,288 FLOPs
    # Linear (MatMul/Gemm): 16 tokens * 16 out * 8 in * 2 = 4,096 FLOPs -> total = 16,384 FLOPs
    fl = roofline.analyze_onnx_flops(onnx_path, batch=1)
    assert fl["conv_flops"] == 12288
    assert fl["matmul_flops"] + fl["gemm_flops"] == 4096
    assert fl["total_flops"] == 16384


def test_patch_vision_and_compare_with_mock_engine():
    torch = pytest.importorskip("torch")

    class DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1, dtype=torch.float16))
            self.model = types.SimpleNamespace(get_image_features=None)

    dummy = DummyModel()
    seen = {}

    def mock_engine(x):
        seen["dtype"] = x.dtype
        seen["contiguous"] = x.is_contiguous()
        return torch.ones((x.shape[0], common.IMAGE_TOKENS, common.FEATURE_DIM), dtype=torch.float32) * 2.0

    bench.patch_vision(dummy, mock_engine)
    inp = torch.randn(2, 3, 8, 8, dtype=torch.float16).transpose(2, 3)  # non-contiguous FP16
    out = dummy.model.get_image_features(inp)
    assert seen["dtype"] == torch.float32
    assert seen["contiguous"] is True
    assert out.pooler_output.dtype == torch.float16
    assert tuple(out.pooler_output.shape) == (2, common.IMAGE_TOKENS, common.FEATURE_DIM)

    ref = {
        "f0": {"pile": [0.0, 0.0, 100.0, 100.0], "dump": None},
        "f1": {"pile": [50.0, 50.0, 150.0, 150.0], "dump": [10.0, 10.0, 30.0, 30.0]},
    }
    other = {
        "f0": {"pile": [0.0, 0.0, 100.0, 100.0], "dump": None},
        "f1": {"pile": [50.0, 50.0, 150.0, 150.0], "dump": None},
    }
    cmp = bench.compare(ref, other)
    assert cmp["pairs"] == 4
    assert cmp["iou_mean"] == pytest.approx(0.75)
    assert cmp["same_box_or_none"] == pytest.approx(0.75)
    assert cmp["both_have_box"] == 2
    assert cmp["per_object_iou_mean"]["pile"] == pytest.approx(1.0)
    assert cmp["per_object_iou_mean"]["dump"] == pytest.approx(0.5)


def test_trt_engine_path_and_merge_reports(tmp_path: pathlib.Path):
    p = trt_engine.engine_path("fp16", root=tmp_path)
    assert p == tmp_path / "vision_fp16.engine"
    (tmp_path / "build_fp32.json").write_text(json.dumps({"layers": 100, "engine_bytes": 1000}))
    (tmp_path / "build_fp16.json").write_text(json.dumps({"layers": 90, "engine_bytes": 500}))
    out_json = tmp_path / "merged_build.json"
    merged = trt_engine.merge_build_reports(root=tmp_path, res=out_json)
    assert set(merged.keys()) == {"fp32", "fp16"}
    assert json.loads(out_json.read_text())["fp16"]["layers"] == 90


def test_roofline_ridge_and_batch_monotonicity():
    # H200 NVL: 835.5 TFLOPS FP16 dense / 4.8 TB/s = 174.06 FLOP/byte
    r = roofline.ridge_point(835.5, 4800.0)
    assert r == pytest.approx(835.5 / 4.8, rel=1e-6)
    assert roofline.roofline_ceiling_tflops(10.0, 835.5, 4800.0) == pytest.approx(48.0)
    assert roofline.roofline_ceiling_tflops(500.0, 835.5, 4800.0) == pytest.approx(835.5)

    ai = roofline.arithmetic_intensity_table(flops_b1=200_000_000_000, param_count=362_731_520)
    for prec in ("fp32", "fp16", "int8"):
        vals = [ai[prec][str(b)]["intensity_flop_per_byte"] for b in (1, 2, 4, 8, 16, 32)]
        assert vals == sorted(vals) and vals[-1] > vals[0]
    assert ai["int8"]["1"]["intensity_flop_per_byte"] > ai["fp32"]["1"]["intensity_flop_per_byte"]


def test_roofline_concrete_ort_fallback_for_dynamic_reshape(tmp_path: pathlib.Path):
    """Dynamic Reshape ops leave unk__ dims in ONNX shape_inference; ORT fallback must recover exact FLOPs."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")

    class DynamicReshapeNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(8, 16, bias=False)

        def forward(self, x):
            b, c, h, w = x.shape
            tokens = x.permute(0, 2, 3, 1).reshape(b, h * w, c)
            return self.proj(tokens)

    mod = DynamicReshapeNet().eval()
    onnx_path = tmp_path / "dyn.onnx"
    export.export_fp32(mod, onnx_path, torch.randn(1, 8, 4, 4))
    fl = roofline.analyze_onnx_flops(onnx_path, batch=1)
    # 16 tokens * 16 out * 8 in * 2 = 4,096 FLOPs (must NOT collapse h*w=16 to 1!)
    assert fl["matmul_flops"] + fl["gemm_flops"] == 4096
    assert fl["total_flops"] == 4096
    assert fl["skipped_ops"] == 0
