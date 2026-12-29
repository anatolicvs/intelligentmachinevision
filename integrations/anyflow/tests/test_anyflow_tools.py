"""Tests of the model-free parts of integrations/anyflow: timing parser, prompt expansion, manifest, summaries.

Run from the repository root (no GPU, no weights):
  pixi run --frozen python -m pytest -q -p no:cacheprovider integrations/anyflow/tests
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import clip_score  # noqa: E402
import site_clips as sc  # noqa: E402
import summarize  # noqa: E402
import timing  # noqa: E402

# ---------------------------------------------------------------- timing


def test_timing_line_round_trip_and_noise_lines():
    lines = [
        "loading weights ...",
        timing.format_line("student_p08_s1_r1", "text_encoding", 0, 0.5),
        timing.format_line("student_p08_s1_r1", "sampling_step", 0, 4.25),
        "Some other ANYFLOW text without the tag format",
        timing.format_line("teacher_p08_s1_r0", "sampling_step", 0, 4.0),
        timing.format_line("student_p08_s1_r1", "sampling_step", 1, 4.75),
    ]
    runs = timing.parse_timing_log("\n".join(lines))
    assert set(runs) == {"student_p08_s1_r1", "teacher_p08_s1_r0"}
    assert runs["student_p08_s1_r1"] == [("text_encoding", 0, 0.5), ("sampling_step", 0, 4.25), ("sampling_step", 1, 4.75)]


def test_timing_line_rejects_white_space():
    with pytest.raises(ValueError):
        timing.format_line("a b", "stage", 0, 1.0)


def test_summarize_run_totals():
    events = [("text_encoding", 0, 0.5), ("sampling_step", 0, 4.0), ("sampling_step", 1, 6.0),
              ("vae_decode", 0, 3.0), ("postprocess", 0, 0.2), ("video_write", 0, 0.7)]
    s = timing.summarize_run(events)
    assert s["nfe"] == 2
    assert s["seconds_per_nfe"] == pytest.approx(5.0)
    assert s["stage_seconds"]["sampling_step"] == pytest.approx(10.0)
    # generation = text encoding + sampling + VAE decode; post-processing and the MP4 writer stay out
    assert s["generation_seconds"] == pytest.approx(13.5)


def test_speedup_of_teacher_over_student():
    student = timing.summarize_run([("text_encoding", 0, 1.0), ("sampling_step", 0, 2.0), ("vae_decode", 0, 1.0)])
    teacher = timing.summarize_run([("text_encoding", 0, 1.0)] + [("sampling_step", i, 2.0) for i in range(10)] + [("vae_decode", 0, 1.0)])
    assert timing.speedup(teacher, student) == pytest.approx(22.0 / 4.0)
    assert timing.speedup(teacher, student, "sampling") == pytest.approx(10.0)


def test_stage_timer_syncs_and_records():
    calls = []
    printed = []
    timer = timing.StageTimer("run1", sync=lambda: calls.append(1), emit=printed.append)
    with timer.stage("vae_decode"):
        pass
    timer.add("sampling_step", 1.5, timer.count("sampling_step"))
    timer.add("sampling_step", 2.5, timer.count("sampling_step"))
    assert len(calls) == 2  # one sync before and one after the timed block
    assert [e[:2] for e in timer.events] == [("vae_decode", 0), ("sampling_step", 0), ("sampling_step", 1)]
    assert timing.parse_timing_log("\n".join(printed))["run1"][2] == ("sampling_step", 1, 2.5)


def test_parse_nvidia_smi_csv():
    text = "\n".join([
        "timestamp, index, utilization.gpu [%], memory.used [MiB], memory.total [MiB]",
        "2026/12/11 10:00:00.000, 0, 50, 1000, 143771",
        "2026/12/11 10:00:00.000, 1, 100, 3000, 143771",
        "2026/12/11 10:00:05.000, 0, 100, 71885.5, 143771",
        "2026/12/11 10:00:05.000, 1, [N/A], 3000, 143771",
    ])
    gpus = timing.parse_nvidia_smi_csv(text)
    assert set(gpus) == {0, 1}
    assert gpus[0]["samples"] == 2
    assert gpus[0]["util_mean_pct"] == pytest.approx(75.0)
    assert gpus[0]["util_mean_loaded_pct"] == pytest.approx(100.0)  # only the sample at 71885.5 MiB counts
    assert gpus[0]["mem_used_max_mib"] == pytest.approx(71885.5)
    assert gpus[0]["mem_used_max_pct"] == pytest.approx(50.0, abs=1e-3)
    assert gpus[1]["samples"] == 1  # the [N/A] row is skipped


def test_parse_host_csv():
    text = "\n".join([
        "1765440000,10.5,120.0,503.5,128",
        "1765440005,30.5,250.5,503.5,128",
        "broken,line",
    ])
    host = timing.parse_host_csv(text)
    assert host["samples"] == 2
    assert host["load1_mean"] == pytest.approx(20.5)
    assert host["load1_max"] == pytest.approx(30.5)
    assert host["ram_used_max_gib"] == pytest.approx(250.5)
    assert host["nproc"] == 128
    assert timing.parse_host_csv("")["samples"] == 0


# ---------------------------------------------------------------- prompt expansion


def test_expand_prompts_of_the_shipped_spec():
    spec = sc.load_spec()
    items = sc.expand_prompts(spec)
    n = len(spec["scenes"]) * len(spec["conditions"]) * len(spec["seeds"])
    assert len(items) == n == 20
    assert len({i["id"] for i in items}) == n
    scenes = {s["id"]: s["text"] for s in spec["scenes"]}
    conditions = {c["id"]: c["text"] for c in spec["conditions"]}
    for item in items:
        assert item["prompt"] == f"{scenes[item['scene']]} {conditions[item['condition']]} {spec['camera']}"
        assert item["id"] == f"{item['scene']}__{item['condition']}__s{item['seed']}"
    assert {i["condition"] for i in items} == {"dust", "low_sun", "overcast", "night_work_lights", "rain"}
    assert {i["scene"] for i in items} == {"wheel_loader", "mini_excavator"}


def test_expand_prompts_seed_override_and_order():
    spec = {"format": sc.SPEC_FORMAT, "camera": "", "scenes": [{"id": "a", "text": "A."}, {"id": "b", "text": "B."}],
            "conditions": [{"id": "x", "text": "X."}], "seeds": [1, 2]}
    assert [i["id"] for i in sc.expand_prompts(spec)] == ["a__x__s1", "a__x__s2", "b__x__s1", "b__x__s2"]
    assert [i["id"] for i in sc.expand_prompts(spec, [7])] == ["a__x__s7", "b__x__s7"]
    assert sc.expand_prompts(spec, [7])[0]["prompt"] == "A. X."
    with pytest.raises(ValueError):
        sc.expand_prompts(spec, [3, 3])


def test_load_spec_rejects_bad_ids(tmp_path):
    bad = {"format": sc.SPEC_FORMAT, "scenes": [{"id": "Wheel Loader", "text": "t"}], "conditions": [{"id": "x", "text": "t"}], "seeds": [1]}
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        sc.load_spec(path)


def test_shards_cover_each_clip_once():
    items = sc.expand_prompts(sc.load_spec())
    parts = [sc.shard(items, i, 4) for i in range(4)]
    ids = [x["id"] for part in parts for x in part]
    assert sorted(ids) == sorted(x["id"] for x in items)
    assert max(len(p) for p in parts) - min(len(p) for p in parts) <= 1
    with pytest.raises(ValueError):
        sc.shard(items, 4, 4)


# ---------------------------------------------------------------- manifest


def _clip(tmp_path, clip_id, data=b"video-bytes"):
    (tmp_path / f"{clip_id}.mp4").write_bytes(data)
    return {"id": clip_id, "file": f"{clip_id}.mp4", "scene": "wheel_loader", "condition": "dust", "prompt": "p",
            "seed": 1, "steps": 4, "guidance_scale": 1.0, "height": 480, "width": 832, "num_frames": 81, "fps": 16,
            "sha256": hashlib.sha256(data).hexdigest()}


def test_manifest_round_trip(tmp_path):
    clips = [_clip(tmp_path, "wheel_loader__rain__s2", b"b"), _clip(tmp_path, "wheel_loader__dust__s1", b"a")]
    generator = {"method": "test", "base_model": {"repo": "r", "revision": "abc"}}
    path = sc.write_manifest(tmp_path, generator, clips, prompt_spec={"file": "site_prompts.json", "sha256": "0"})
    manifest = sc.load_manifest(path)
    assert manifest["format"] == sc.FORMAT
    assert [c["id"] for c in manifest["clips"]] == ["wheel_loader__dust__s1", "wheel_loader__rain__s2"]  # sorted
    assert manifest["generator"] == generator
    assert not (tmp_path / "manifest.json.partial").exists()


def test_manifest_detects_changed_file(tmp_path):
    clip = _clip(tmp_path, "c1")
    path = sc.write_manifest(tmp_path, {}, [clip])
    (tmp_path / "c1.mp4").write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash"):
        sc.load_manifest(path)
    assert sc.load_manifest(path, check_files=False)["clips"][0]["id"] == "c1"


@pytest.mark.parametrize("change", ["absolute", "parent", "missing_key", "duplicate", "format"])
def test_manifest_contract_violations(tmp_path, change):
    clip = _clip(tmp_path, "c1")
    manifest = {"format": sc.FORMAT, "generator": {}, "clips": [clip]}
    if change == "absolute":
        clip["file"] = str(tmp_path / "c1.mp4")
    elif change == "parent":
        clip["file"] = "../c1.mp4"
    elif change == "missing_key":
        del clip["seed"]
    elif change == "duplicate":
        manifest["clips"] = [clip, dict(clip)]
    else:
        manifest["format"] = "other/1"
    with pytest.raises(ValueError):
        sc.validate_manifest(manifest)


# ---------------------------------------------------------------- CLIP frame choice and summary


def test_frame_indices():
    assert clip_score.frame_indices(81) == [round(i * 80 / 15) for i in range(16)]
    assert clip_score.frame_indices(81)[0] == 0 and clip_score.frame_indices(81)[-1] == 80
    assert clip_score.frame_indices(5) == [0, 1, 2, 3, 4]
    with pytest.raises(ValueError):
        clip_score.frame_indices(0)


def _run(role, repeat, sampling, sha="h"):
    events = [("text_encoding", 0, 1.0)] + [("sampling_step", i, sampling) for i in range(4 if role == "student" else 100)] + [("vae_decode", 0, 2.0)]
    return {"run": f"{role}_p08_s1_r{repeat}", "role": role, "repeat": repeat, "call": {}, "frames_sha256": sha,
            "memory": {"peak_allocated_mib": 1000.0 + repeat, "peak_reserved_mib": 2000.0}, **timing.summarize_run(events)}


def test_summarize_prompt_skips_warmup_and_computes_speedup():
    record = {"prompt_index": 8, "prompt_name": "08_jeep", "seed": 1, "gpu": "GPU", "memory_after_load": {"allocated_mib": 5.0},
              "runs": [_run("student", 0, 9.0, "w"), _run("student", 1, 3.0), _run("student", 2, 3.0), _run("teacher", 0, 3.0, "t")]}
    clip = {"student_p08_s1_r1": 30.0, "teacher_p08_s1_r0": 31.0}
    row = summarize.summarize_prompt(record, clip)
    s, t = row["student"], row["teacher"]
    assert s["runs_measured"] == 2
    assert s["warmup_generation_seconds"] == pytest.approx(1 + 36 + 2)
    assert s["generation_seconds"] == pytest.approx(1 + 12 + 2)
    assert s["same_frames_in_measured_runs"] is True
    assert t["nfe"] == 100
    assert row["speedup_generation"] == pytest.approx((1 + 300 + 2) / 15)
    assert row["speedup_sampling"] == pytest.approx(300 / 12)
    assert (s["clip_score"], t["clip_score"]) == (30.0, 31.0)


# ---------------------------------------------------------------- batching


def test_batches_cover_all_items_in_order():
    items = list(range(7))
    groups = sc.batches(items, 3)
    assert groups == [[0, 1, 2], [3, 4, 5], [6]]
    assert sc.batches(items, 10) == [items]
    with pytest.raises(ValueError):
        sc.batches(items, 0)


def _batch_records(size, seconds_per_batch, clips):
    records = []
    for b, group in enumerate(sc.batches(list(range(clips)), size)):
        for _ in group:
            records.append({"batch_size": size, "batch_index": b, "batch_clips": len(group),
                            "batch_generation_seconds": seconds_per_batch[b], "peak_allocated_mib": 1000.0 + b})
    return records


def test_batch_throughput_leaves_out_the_warmup_batch():
    # 3 batches of 4 clips; the first is slow (warm-up), the others take 36 s each: 4 clips in 36 s = 400 clips/h.
    row = sc.batch_throughput(_batch_records(4, [60.0, 36.0, 36.0], 12), gpus=4)
    assert row["clips_timed"] == 8
    assert row["seconds_per_clip"] == pytest.approx(9.0)
    assert row["clips_per_hour_gpu"] == pytest.approx(400.0)
    assert row["clips_per_hour_node"] == pytest.approx(1600.0)
    assert row["peak_allocated_mib"] == pytest.approx(1002.0)


def test_batch_throughput_with_one_batch_uses_it():
    row = sc.batch_throughput(_batch_records(8, [72.0], 8), gpus=1)
    assert row["clips_timed"] == 8
    assert row["clips_per_hour_gpu"] == pytest.approx(400.0)

