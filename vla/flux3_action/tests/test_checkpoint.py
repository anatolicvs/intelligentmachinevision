"""The released DROID packages, read from their safetensors headers (no weights are loaded)."""

from __future__ import annotations

import json
import math

import pytest

from vla.flux3_action import fetch, pins

safetensors = pytest.importorskip("safetensors")
needs = pytest.mark.skipif(not (pins.HUB_DIR / "variants" / "fp8r" / "model.safetensors").exists(),
                           reason="packages not downloaded")


def header(variant: str) -> dict[str, tuple[str, tuple[int, ...]]]:
    path = pins.HUB_DIR / pins.VARIANTS[variant]["subfolder"] / "model.safetensors"
    with safetensors.safe_open(str(path), "pt") as f:
        return {k: (f.get_slice(k).get_dtype(), tuple(f.get_slice(k).get_shape())) for k in f.keys()}


@needs
def test_root_is_bf16_with_the_published_parameter_count():
    h = header("root")
    assert {dt for dt, _ in h.values()} == {"BF16"}
    assert sum(math.prod(shape) for _, shape in h.values()) == pins.ROOT_BF16_PARAMETERS
    modules = {k.split(".")[1] for k in h}
    assert {"content_mode_blocks", "single_blocks", "txt_mode_blocks", "emb_in", "final_layer"} <= modules
    assert any(".action_prediction_droid." in k for k in h)


@needs
@pytest.mark.parametrize("variant", ["gd", "sd"])
def test_distilled_variants_have_the_root_layout(variant):
    assert header(variant) == header("root")


@needs
def test_fp8r_is_rowwise_e4m3_except_the_action_heads():
    root, h = header("root"), header("fp8r")
    scales = {k: v for k, v in h.items() if k.endswith(".weight_scale")}
    assert set(h) - set(scales) == set(root)  # same tensors plus one scale per quantized weight
    fp8 = {k for k, (dt, _) in h.items() if dt == "F8_E4M3"}
    assert {k[: -len("_scale")] for k in scales} == fp8
    for k in fp8:
        assert h[k][1] == root[k][1] and len(root[k][1]) == 2
        assert scales[k + "_scale"] == ("F32", (root[k][1][0],))  # one FP32 scale per output row
    linear_bf16 = {k for k, (dt, shape) in h.items() if dt == "BF16" and len(shape) == 2}
    assert linear_bf16 and all("action_prediction_droid" in k for k in linear_bf16)
    assert all(k.split(".")[1] in {"emb_in", "final_layer", "early_stream_modulations",
                                   "single_stream_modulations"} for k in linear_bf16)
    # the action mode blocks themselves are quantized
    assert any(k.startswith("dit.content_mode_blocks.action_prediction_droid.") for k in fp8)


@needs
def test_configs_match_their_manifests():
    for variant in pins.VARIANTS:
        d = pins.HUB_DIR / pins.VARIANTS[variant]["subfolder"]
        manifest = json.loads((d / "manifest.json").read_text())["sha256"]
        assert manifest["model.safetensors"] == pins.VARIANTS[variant]["sha256"]
        for name in ("config.json", "config.native.json"):
            if name in manifest:
                assert fetch.sha256(d / name) == manifest[name], (variant, name)


@needs
def test_processors_are_identical_and_identity():
    pre = [json.loads((pins.HUB_DIR / pins.VARIANTS[v]["subfolder"] / "policy_preprocessor.json").read_text())
           for v in ("root", "gd", "sd")]
    assert pre[0] == pre[1] == pre[2]
    steps = [s.get("registry_name") for s in pre[0]["steps"]]
    assert steps[-1] == "flux3_camera_resize" and "normalizer_processor" in steps
