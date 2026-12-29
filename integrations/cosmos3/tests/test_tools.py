"""Tests of the small tools of integrations/cosmos3 (ours). CPU only, no cosmos-framework necessary.

Covered: compat_overrides.py, fetch_assets.py, infer_inputs.py, infer_report.py, libero_report.py, policy_probe.py.
Run from the repository root:
    pixi run --frozen python -m pytest -q -p no:cacheprovider integrations/cosmos3/tests/test_tools.py
"""

from __future__ import annotations

import base64
import json
import math
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import compat_overrides  # noqa: E402
import fetch_assets  # noqa: E402
import infer_inputs  # noqa: E402
import infer_report  # noqa: E402
import libero_report  # noqa: E402
import policy_probe  # noqa: E402

# ---------------------------------------------------------------------------- compat_overrides

REFERENCE = {
    "_type": "pkg.Top",
    "resolution": "720",
    "diffusion": {"_type": "pkg.Diffusion", "patch": 2},
    "vlm": {"_type": "pkg.Vlm", "weights": {"_type": "pkg.Weights", "enabled": True}},
    "tokenizer": {"_target_": "pkg.Vae", "path": "x"},
}
DEFAULTS = {
    "pkg.Diffusion": {"patch": 2, "lidar_patch": None, "views": 0},
    "pkg.Vlm": {"qk_norm": False},
    "pkg.Weights": {"enabled": True, "format": "hf"},
}
ALL_FIELDS = {"pkg.Diffusion": ["patch", "lidar_patch", "views"], "pkg.Vlm": ["qk_norm", "weights"], "pkg.Weights": ["enabled", "format"]}


def test_typed_sections_finds_nested_classes_only():
    sections = compat_overrides.typed_sections(REFERENCE)
    assert sections == {("diffusion",): "pkg.Diffusion", ("vlm",): "pkg.Vlm", ("vlm", "weights"): "pkg.Weights"}


def test_missing_fields_takes_the_class_default_and_keeps_export_values():
    export = {"diffusion": {"patch": 4}, "vlm": {"qk_norm": True, "weights": {"enabled": False}}}
    fields = compat_overrides.missing_fields(export, compat_overrides.typed_sections(REFERENCE), DEFAULTS.__getitem__)
    assert fields == [("diffusion.lidar_patch", None), ("diffusion.views", 0), ("vlm.weights.format", "hf")]
    assert all(not path.endswith(".patch") for path, _ in fields)        # a value of the export is never replaced


def test_a_section_that_the_export_lacks_is_skipped():
    fields = compat_overrides.missing_fields({"diffusion": {"patch": 2, "lidar_patch": None, "views": 0}},
                                             compat_overrides.typed_sections(REFERENCE), DEFAULTS.__getitem__)
    assert fields == []


def test_obsolete_fields():
    export = {"diffusion": {"patch": 2, "old_flag": True}, "vlm": {"weights": {"enabled": True}}}
    assert compat_overrides.obsolete_fields(export, compat_overrides.typed_sections(REFERENCE), ALL_FIELDS.__getitem__) == ["diffusion.old_flag"]


def test_overrides_are_read_back_by_omegaconf_as_the_same_values():
    omegaconf = pytest.importorskip("omegaconf")
    fields = [("a.none", None), ("a.flag", False), ("a.count", 0), ("a.ratio", 0.1), ("a.name", "block"), ("a.pair", [2, 2])]
    overrides = compat_overrides.to_overrides(fields)
    assert overrides[0] == "model.config.a.none=null" and overrides[1] == "model.config.a.flag=false"
    merged = omegaconf.OmegaConf.to_container(omegaconf.OmegaConf.from_dotlist(overrides))["model"]["config"]["a"]
    assert merged == {"none": None, "flag": False, "count": 0, "ratio": 0.1, "name": "block", "pair": [2, 2]}


# ---------------------------------------------------------------------------- fetch_assets

API_ANSWER = {"gated": False, "sha": "abc", "siblings": [
    {"rfilename": "README.md", "size": 1000},
    {"rfilename": "iter1000/model-00001.safetensors", "size": 5_000_000_000},
    {"rfilename": "iter2000/model-00001.safetensors", "size": 4_000_000_000},
    {"rfilename": "iter2000/config.json", "size": 7000},
]}


def test_selected_files_uses_the_patterns():
    item = fetch_assets.Item("x", "org/repo", "model", ("iter2000/*", "README.md"), "", "license", "use")
    names = [name for name, _ in fetch_assets.selected_files(API_ANSWER, item.include)]
    assert names == ["README.md", "iter2000/model-00001.safetensors", "iter2000/config.json"]
    assert fetch_assets.matches("anything", ()) is True


def test_check_item_size_limit_and_gate():
    item = fetch_assets.Item("x", "org/repo", "model", (), "", "license", "use")
    row = fetch_assets.check_item(API_ANSWER, item, limit_gb=80)
    assert row["ok"] and row["files"] == 4 and row["size_gb"] == pytest.approx(9.0, abs=0.01)
    assert not fetch_assets.check_item(API_ANSWER, item, limit_gb=8)["ok"]
    gated = fetch_assets.check_item({**API_ANSWER, "gated": "auto"}, item)
    assert not gated["ok"] and "gated" in gated["reason"]
    none = fetch_assets.check_item(API_ANSWER, fetch_assets.Item("x", "org/repo", "model", ("nothing/*",), "", "l", "u"))
    assert not none["ok"] and none["reason"] == "no file fits the patterns"


def test_every_item_of_the_list_is_complete():
    keys = [item.key for item in fetch_assets.ITEMS]
    assert len(keys) == len(set(keys))
    for item in fetch_assets.ITEMS:
        assert item.kind in ("model", "dataset") and item.license and item.use and "/" in item.repo


# ---------------------------------------------------------------------------- infer_inputs

def test_localize_replaces_urls_and_stops_without_a_local_copy(tmp_path: Path):
    (tmp_path / "clip.mp4").write_bytes(b"x")
    (tmp_path / "clip.json").write_text("[]")
    sample = {"model_mode": "wam", "vision_path": "https://host/a/b/clip.mp4?raw=1", "action_path": "https://host/a/clip.json",
              "extra": {"golden_action_path": "https://host/a/clip.json", "golden_mse_max": 0.05}, "prompt": "p"}
    local = infer_inputs.localize(sample, tmp_path)
    assert local["vision_path"] == str((tmp_path / "clip.mp4").resolve())
    assert local["extra"]["golden_action_path"] == str((tmp_path / "clip.json").resolve())
    assert local["extra"]["golden_mse_max"] == 0.05 and sample["vision_path"].startswith("https://")   # the input is not changed
    assert infer_inputs.remaining_urls(local) == []
    with pytest.raises(FileNotFoundError):
        infer_inputs.localize({"vision_path": "https://host/missing.mp4"}, tmp_path)


def test_remaining_urls_finds_nested_urls():
    assert infer_inputs.remaining_urls({"a": [{"b": "http://x/y"}], "c": "plain"}) == ["http://x/y"]


def test_infer_inputs_command_line(tmp_path: Path, capsys):
    upstream, assets, out = tmp_path / "up", tmp_path / "assets", tmp_path / "out"
    upstream.mkdir(), assets.mkdir()
    (assets / "v.mp4").write_bytes(b"x")
    (upstream / "one.json").write_text(json.dumps({"model_mode": "forward_dynamics", "domain_name": "d", "vision_path": "https://h/v.mp4"}))
    assert infer_inputs.main(["--upstream", str(upstream), "--assets", str(assets), "--out", str(out), "--set", "num_steps=10", "one"]) == 0
    written = json.loads((out / "one.json").read_text())
    assert written["num_steps"] == 10 and written["vision_path"].endswith("v.mp4")


# ---------------------------------------------------------------------------- infer_report

def test_psnr_per_frame_known_values():
    reference = np.zeros((3, 4, 4, 3), dtype=np.uint8)
    video = reference.copy()
    video[1] += 255                      # every value wrong by the full range: 0 dB
    video[2, 0, 0, 0] = 16               # one value of 48 wrong by 16
    values = infer_report.psnr_per_frame(video, reference)
    assert values[0] == math.inf
    assert values[1] == pytest.approx(0.0, abs=1e-9)
    assert values[2] == pytest.approx(10 * math.log10(255.0**2 / (16.0**2 / 48)), rel=1e-9)
    with pytest.raises(ValueError):
        infer_report.psnr_per_frame(video[:2], reference)


def test_action_errors_groups():
    recorded = np.zeros((16, 10))
    predicted = recorded.copy()
    predicted[:, 0] = 0.3                # one position number
    predicted[:, 9] = -2.0               # the gripper
    errors = infer_report.action_errors(predicted, recorded)
    assert errors["mse_position"] == pytest.approx(0.09 / 3)
    assert errors["mse_rotation"] == 0.0
    assert errors["mse_gripper"] == pytest.approx(4.0)
    assert errors["mse"] == pytest.approx((0.09 + 4.0) / 10)
    assert errors["max_abs"] == pytest.approx(2.0)


def test_gpu_peak_and_benchmark_times():
    assert infer_report.gpu_peak_mib("501\n12333\n\n7000\n") == 12333
    assert infer_report.gpu_peak_mib("") is None
    benchmark = {"all": {"OmniInference.generate_batch": [1.2, 1.0], "[warmup] OmniInference.generate_batch": [31.95],
                         "OmniMoTModel.generate_samples_from_batch": [0.7, 0.6], "OmniMoTModel.decode": [0.5, 0.3]}}
    times = infer_report.benchmark_times(benchmark)
    assert times["sample_seconds"] == pytest.approx(1.1) and times["first_sample_seconds"] == 31.95
    assert times["denoise_seconds"] == pytest.approx(0.65) and times["decode_seconds"] == pytest.approx(0.4)
    assert infer_report.benchmark_times({})["sample_seconds"] is None


def test_first_output_and_markdown():
    assert infer_report.first_output({"outputs": [{"content": {"action": [[1.0]]}, "files": []}]}) == {"action": [[1.0]]}
    assert infer_report.first_output({"status": "error", "outputs": []}) == {}
    report = {"modes": {"policy": {"sample_seconds": 1.189, "first_sample_seconds": 12.66, "gpu_peak_mib": 11853,
                                   "action_error": {"mse": 0.23814}, "psnr_db_mean_after_first": 22.5}}}
    assert infer_report.to_markdown(report).splitlines()[-1] == "| `policy` | 1.189 s | 12.66 s | 11853 MiB | 0.2381 | 22.5 dB |"


def test_frame_sheet_size():
    pytest.importorskip("PIL")
    video = np.zeros((17, 48, 64, 3), dtype=np.uint8)
    sheet = infer_report.frame_sheet([("recorded", video), ("predicted", video)], [0, 8, 16], cell=(64, 48))
    assert sheet.size == (150 + 3 * 64, 22 + 2 * 48)


# ---------------------------------------------------------------------------- libero_report

SUMMARY = {"task_suite": "libero_10", "task_results": [
    {"task_id": 0, "task_description": "put the soup in the basket", "episode_results": [
        {"episode": 0, "success": True, "steps": 180, "error": None, "elapsed_s": 20.5},
        {"episode": 1, "success": False, "steps": 520, "error": None, "elapsed_s": 60.0}]},
    {"task_id": 8, "task_description": "put both moka pots on the stove", "episode_results": [
        {"episode": 0, "success": True, "steps": 300, "error": None, "elapsed_s": 31.0}]},
]}


def test_episodes_from_summary_has_the_contract_keys():
    episodes = libero_report.episodes_from_summary(SUMMARY, seed=7, job="123", host="node")
    assert len(episodes) == 3
    assert all(key in episodes[0] for key in libero_report.CONTRACT_KEYS)
    # The client counts its 10 wait steps. A trial line counts policy actions only, as vla/libero_eval does.
    assert episodes[1] == {"suite": "libero_10", "task_id": 0, "task": "put the soup in the basket", "trial": 1, "success": False,
                           "steps": 510, "seconds": 60.0, "seed": 7, "max_steps": 510, "steps_with_wait": 520, "error": None,
                           "job": "123", "host": "node"}
    assert episodes[0]["steps"] == 170 and episodes[0]["steps_with_wait"] == 180
    assert libero_report.check_episodes(episodes) == []


def test_wait_steps_are_the_default_of_the_upstream_client_and_can_change():
    assert libero_report.episodes_from_summary(SUMMARY, seed=7, wait_steps=0)[1]["steps"] == 520
    source = Path(__file__).resolve().parents[3] / "third_party/cosmos-framework/cosmos_framework/simulation/libero/closed_loop_eval.py"
    if not source.is_file():
        pytest.skip("submodule third_party/cosmos-framework is not checked out")
    assert f'"--warmup_steps", type=int, default={libero_report.WAIT_STEPS},' in source.read_text()


def test_an_error_text_or_a_double_trial_is_a_problem():
    episodes = libero_report.episodes_from_summary(SUMMARY, seed=7)
    episodes[0]["error"] = "server error: timed out"
    problems = libero_report.check_episodes(episodes + [dict(episodes[2])])
    assert len(problems) == 2 and "server error" in problems[0] and "two times" in problems[1]


def test_convert_command_line_stops_on_an_error(tmp_path: Path):
    good = tmp_path / "good.json"
    good.write_text(json.dumps(SUMMARY))
    out = tmp_path / "episodes.jsonl"
    assert libero_report.main(["convert", "--suite", "libero_10", "--seed", "7", "--out", str(out), str(good)]) == 0
    assert len(libero_report.read_episodes([out])) == 3
    bad_summary = json.loads(json.dumps(SUMMARY))
    bad_summary["task_results"][0]["episode_results"][0]["error"] = "server error: boom"
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(bad_summary))
    assert libero_report.main(["convert", "--suite", "libero_10", "--seed", "7", "--out", str(out), str(bad)]) == 2
    assert libero_report.main(["convert", "--suite", "libero_goal", "--seed", "7", "--out", str(out), str(good)]) == 2


def test_read_episodes_needs_the_contract_keys(tmp_path: Path):
    path = tmp_path / "e.jsonl"
    path.write_text('{"suite": "libero_10", "task_id": 0}\n')
    with pytest.raises(ValueError, match="missing keys"):
        libero_report.read_episodes([path])


def _episodes(successes: int, trials: int, task_id: int = 0) -> list[dict]:
    return [{"suite": "libero_10", "task_id": task_id, "task": f"task {task_id}", "trial": trial, "success": trial < successes,
             "steps": 100, "seconds": 1.0, "seed": 7} for trial in range(trials)]


def test_compare_uses_the_statistics_of_lesson_a():
    pytest.importorskip("scipy")
    stats = libero_report._stats()
    ours = _episodes(48, 50, 0) + _episodes(30, 50, 8)
    other = _episodes(46, 50, 0) + _episodes(31, 50, 8)
    report = libero_report.compare(ours, other, "A", "B")
    assert report["ours_total"]["successes"] == 78 and report["other_total"]["successes"] == 77
    low, high = stats.wilson_interval(78, 100)
    assert report["ours_total"]["low"] == pytest.approx(100 * low) and report["ours_total"]["high"] == pytest.approx(100 * high)
    low, high = stats.difference_interval(78, 100, 77, 100)
    assert report["difference"]["low"] == pytest.approx(100 * low) and report["difference"]["high"] == pytest.approx(100 * high)
    assert report["difference"]["verdict"] == "not distinguishable"
    assert [row["task_id"] for row in report["tasks"]] == [0, 8]
    table = libero_report.to_markdown(report)
    assert table.splitlines()[0] == "| Task | A | B | A minus B, in points | Verdict |"
    assert "48 / 50 (96.0 %)" in table and "**`libero_10`, all tasks**" in table


def test_compare_finds_a_clear_difference_and_rejects_two_suites():
    pytest.importorskip("scipy")
    report = libero_report.compare(_episodes(95, 100), _episodes(60, 100), "A", "B")
    assert report["difference"]["verdict"] == "distinguishable" and report["difference"]["low"] > 0
    other = _episodes(5, 10)
    for episode in other:
        episode["suite"] = "libero_goal"
    with pytest.raises(ValueError, match="one task suite"):
        libero_report.compare(_episodes(5, 10), other, "A", "B")


def test_compare_command_line_pools_files_and_skips_tasks(tmp_path: Path, capsys):
    pytest.importorskip("scipy")
    def write(name: str, episodes: list[dict]) -> str:
        path = tmp_path / name
        path.write_text("".join(json.dumps(episode) + "\n" for episode in episodes))
        return str(path)
    ours = write("ours.jsonl", _episodes(48, 50, 0) + _episodes(49, 50, 8))
    seed_a = write("a.jsonl", _episodes(47, 50, 0) + _episodes(31, 50, 8))
    seed_b = write("b.jsonl", _episodes(49, 50, 0) + _episodes(26, 50, 8))
    out = tmp_path / "compare.json"
    assert libero_report.main(["compare", "--ours", ours, "--other", seed_a, seed_b, "--json", str(out)]) == 0
    report = json.loads(out.read_text())
    assert report["other_total"]["successes"] == 153 and report["other_total"]["trials"] == 200 and report["skipped_tasks"] == []
    assert libero_report.main(["compare", "--ours", ours, "--other", seed_a, seed_b, "--skip-tasks", "8", "--json", str(out)]) == 0
    report = json.loads(out.read_text())
    assert report["ours_total"]["trials"] == 50 and report["other_total"]["successes"] == 96 and report["skipped_tasks"] == [8]
    assert [row["task_id"] for row in report["tasks"]] == [0]
    assert "all tasks" in capsys.readouterr().out


def test_step_limits_are_the_limits_of_the_upstream_client():
    """The table must stay equal to TASK_MAX_STEPS of closed_loop_eval.py in the submodule."""
    source = Path(__file__).resolve().parents[3] / "third_party/cosmos-framework/cosmos_framework/simulation/libero/closed_loop_eval.py"
    if not source.is_file():
        pytest.skip("submodule third_party/cosmos-framework is not checked out")
    text = source.read_text()
    for suite, limit in libero_report.TASK_MAX_STEPS.items():
        assert f'"{suite}": {limit},' in text


# ---------------------------------------------------------------------------- policy_probe

def _decode_png(data: bytes) -> np.ndarray:
    """A minimal PNG reader for the files of png_bytes (8-bit RGB, filter type 0)."""
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    position, chunks = 8, {}
    while position < len(data):
        length, kind = struct.unpack(">I4s", data[position: position + 8])
        body = data[position + 8: position + 8 + length]
        (crc,) = struct.unpack(">I", data[position + 8 + length: position + 12 + length])
        assert crc == zlib.crc32(kind + body) & 0xFFFFFFFF
        chunks[kind] = body
        position += 12 + length
    width, height, depth, colour = struct.unpack(">IIBB", chunks[b"IHDR"][:10])
    assert (depth, colour) == (8, 2)
    raw = zlib.decompress(chunks[b"IDAT"])
    rows = np.frombuffer(raw, dtype=np.uint8).reshape(height, 1 + width * 3)
    assert (rows[:, 0] == 0).all()
    return rows[:, 1:].reshape(height, width, 3)


def test_png_bytes_round_trip():
    image = policy_probe.test_image(height=32, width=64, seed=3)
    assert image.shape == (32, 64, 3) and image.dtype == np.uint8
    assert np.array_equal(_decode_png(policy_probe.png_bytes(image)), image)
    with pytest.raises(ValueError):
        policy_probe.png_bytes(image.astype(np.float32))


def test_png_bytes_is_readable_by_pillow():
    pil = pytest.importorskip("PIL.Image")
    import io

    image = policy_probe.test_image()
    decoded = np.asarray(pil.open(io.BytesIO(policy_probe.png_bytes(image))).convert("RGB"))
    assert decoded.shape == (256, 512, 3) and np.array_equal(decoded, image)


def test_build_request_has_the_four_fields_of_the_server():
    request = policy_probe.build_request(policy_probe.test_image(16, 32), "put the bowl on the plate")
    assert sorted(request) == ["domain_name", "image", "image_size", "prompt"]
    assert request["domain_name"] == "libero" and request["image_size"] == 256
    assert base64.b64decode(request["image"])[:4] == b"\x89PNG"


def test_describe_answer_and_times():
    single = policy_probe.describe_answer({"action": [[0.0] * 10] * 16, "video": ["a"] * 17})
    assert single["action_steps"] == 16 and single["action_numbers"] == 10 and single["video_frames"] == 17
    batch = policy_probe.describe_answer({"actions": [[[0.0] * 10] * 16] * 8})
    assert batch["batch_size"] == 8 and batch["action_steps"] == 16
    assert "error" in policy_probe.describe_answer({"action": [], "error": "boom"})
    times = policy_probe.summarize_times([30.0, 2.0, 4.0, 3.0])
    assert times == {"first_s": 30.0, "median_later_s": 3.0, "min_later_s": 2.0, "max_later_s": 4.0, "calls": 4}
    assert policy_probe.summarize_times([1.5])["median_later_s"] == 1.5


# ---------------------------------------------------------------------------- action_head_audit

import action_head_audit  # noqa: E402

DOMAIN_SOURCE = '''
EMBODIMENT_TO_DOMAIN_ID: dict[str, int] = {
    "no_action": 0,
    "libero": 5,
    "droid_lerobot": 8,
    "robomind-franka": 8,  # the same robot
    "so101-molmo-midtrain-15hz": 25,
}

EMBODIMENT_TO_RAW_ACTION_DIM: dict[str, int] = {
    "droid_lerobot": 10,
}
'''


def test_read_domain_names_reads_the_first_table_only():
    names = action_head_audit.read_domain_names(DOMAIN_SOURCE)
    assert names == {0: ["no_action"], 5: ["libero"], 8: ["droid_lerobot", "robomind-franka"], 25: ["so101-molmo-midtrain-15hz"]}


def test_domain_table_of_the_submodule_has_the_names_that_the_lesson_uses():
    if not action_head_audit.DOMAIN_FILE.is_file():
        pytest.skip("submodule third_party/cosmos-framework is not checked out")
    names = action_head_audit.read_domain_names(action_head_audit.DOMAIN_FILE.read_text())
    assert names[5] == ["libero"] and "bridge_orig_lerobot" in names[7] and "droid_lerobot" in names[8]
    assert names[25] == ["so101-molmo-midtrain-15hz"]


def test_trained_rows():
    assert action_head_audit.trained_rows([0.0, 0.2, 0.0, 1e-9]) == [1, 3]


@pytest.mark.parametrize("layout", ["framework", "diffusers"])
def test_audit_reads_both_checkpoint_layouts(tmp_path: Path, layout: str):
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    bias_in, bias_out = torch.zeros(32, 16), torch.zeros(32, 64)
    bias_in[5], bias_out[5] = 0.1, 0.01            # trained way in and way out
    bias_in[8] = 0.3                               # a way in without a way out does not count
    if layout == "framework":
        tensors = {"model.net.action2llm.bias.weight": bias_in, "model.net.llm2action.bias.weight": bias_out, "model.net.other": torch.ones(2)}
        safetensors_torch.save_file(tensors, str(tmp_path / "model-00001-of-00001.safetensors"))
    else:
        (tmp_path / "transformer").mkdir()
        tensors = {"action_proj_in.bias.weight": bias_in.to(torch.bfloat16), "action_proj_out.bias.weight": bias_out.to(torch.bfloat16)}
        safetensors_torch.save_file(tensors, str(tmp_path / "transformer" / "diffusion_pytorch_model.safetensors"))
    report = action_head_audit.audit(tmp_path, {5: ["libero"], 8: ["droid_lerobot"]})
    assert report["trained_in"] == [5, 8] and report["trained_out"] == [5] and report["trained"] == [5]
    assert report["trained_names"] == {"5": ["libero"]}
    assert report["rows"] == 32 and report["action_slots"] == 64 and report["hidden_size"] == 16


def test_audit_reports_a_checkpoint_without_action_tables(tmp_path: Path):
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    safetensors_torch.save_file({"weight": torch.ones(2)}, str(tmp_path / "model.safetensors"))
    report = action_head_audit.audit(tmp_path, {})
    assert "error" in report and report["trained"] == []
