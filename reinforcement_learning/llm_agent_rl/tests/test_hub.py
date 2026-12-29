"""The model folder of the Hugging Face Hub (hub.py): export, check and read back, on a tiny model. CPU, no download."""

import json
import shlex
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import agent_rl as ar  # noqa: E402
import hub  # noqa: E402
from test_agent_rl import tiny_model  # noqa: E402


def write_run(root: Path, job: str, seeds: dict, saved_seed: int | None = 0) -> Path:
    """A run folder as slurms/llm_agent_rl.sh leaves it. seeds: {method: [seed, ...]}; a seed below 0 failed."""
    run = root / f"run_{job}"
    (run / "weights").mkdir(parents=True)
    (run / f"run_info_{job}.json").write_text(json.dumps(
        {"job": job, "gpu": "test GPU", "runs_per_gpu": 2, "train_args": "--deterministic"}))
    for method, values in seeds.items():
        for seed in values:
            d = run / method / f"seed{abs(seed)}"
            d.mkdir(parents=True)
            log = [{"kind": "eval", "update": 0, "success": 0.25}, {"kind": "eval", "update": 10, "success": 0.75}]
            (d / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in log))
            (d / "config.json").write_text(json.dumps({"method": method, "seed": abs(seed), "model": "M", "out": "O",
                                                       "updates": 10, "deterministic": True, "save_weights": "S",
                                                       "tag": "", "memory_fraction": 0.0}))
            if seed < 0:
                continue  # a failed run leaves no weights.json
            weights = {"digests": [{"update": 0, "policy_sha256": "a"}, {"update": 10, "policy_sha256": f"{method}{seed}"}],
                       "critic_sha256": None}
            if seed == saved_seed:
                folder = run / "weights" / f"{method}_seed{seed}"
                model = tiny_model(seed=len(method)).to(torch.bfloat16)
                model.save_pretrained(folder, safe_serialization=True)
                weights["saved"] = {"dtype": "bfloat16", "model_safetensors_sha256": hub.file_sha256(
                    folder / "model.safetensors"), "eval": {"success": 0.5, "successes": [1, 0]}}
            (d / "weights.json").write_text(json.dumps(weights))
    return run


@pytest.fixture
def runs(tmp_path):
    first = write_run(tmp_path, "1", {"ppo": [0, 1], "grpo": [0, -1]})
    later = write_run(tmp_path, "2", {"grpo": [1]}, saved_seed=None)
    return [first, later]


def test_export_reads_back_bit_for_bit(tmp_path, runs):
    from transformers import AutoModelForCausalLM

    folder = tmp_path / "hub"
    hub.export(runs, folder)
    assert hub.check(runs, folder) == 0
    for i, method in enumerate(hub.METHODS):
        back = AutoModelForCausalLM.from_pretrained(folder / method, dtype=torch.bfloat16).state_dict()
        sent = tiny_model(seed=len(method)).to(torch.bfloat16).state_dict()
        assert back.keys() == sent.keys()
        assert all(torch.equal(back[k], sent[k]) for k in sent)
    meta = json.loads((folder / "manifest.json").read_text())
    assert meta["policies"]["ppo"]["training_outcomes_fixed"] == "10"
    assert set(meta["code"]["files_sha256"]) == set(hub.CODE)


def test_a_later_run_fills_a_failed_seed(runs):
    rows = hub.run_rows(runs)
    assert sorted(rows["grpo"], key=int) == ["0", "1"]
    assert rows["grpo"]["1"]["job"] == "2" and rows["grpo"]["0"]["job"] == "1"
    assert rows["ppo"]["1"]["final_success"] == 0.75


def test_check_finds_a_changed_file_and_a_pickle(tmp_path, runs):
    folder = tmp_path / "hub"
    hub.export(runs, folder)
    (folder / "ppo" / "extra.bin").write_bytes(b"x")
    assert hub.check(runs, folder) == 1
    (folder / "ppo" / "extra.bin").unlink()
    with open(folder / "grpo" / "model.safetensors", "r+b") as f:
        f.seek(-1, 2)
        last = f.read(1)
        f.seek(-1, 2)
        f.write(bytes([last[0] ^ 1]))
    assert hub.check(runs, folder) == 1


def test_the_command_of_the_card_is_a_valid_training_command(runs, monkeypatch):
    cfg = json.loads((runs[0] / "ppo" / "seed0" / "config.json").read_text())
    seen = {}
    monkeypatch.setattr(ar, "train", lambda args: seen.update(vars(args)))  # parse only, no training
    ar.main(shlex.split(hub.command(cfg))[2:])  # without "python agent_rl.py"
    assert seen["method"] == "ppo" and seen["deterministic"] and seen["save_weights"] == "OUT/policy"
    assert seen["updates"] == cfg["updates"]


@pytest.mark.skipif(not __import__("os").environ.get("LLM_AGENT_RL_MODEL"), reason="LLM_AGENT_RL_MODEL is not set")
def test_play_is_greedy_whatever_the_generation_config_of_the_folder_says(tmp_path):
    # A folder saved by transformers 4.50 or later carries the sampling defaults of the base model. transformers copies
    # them into each generate call that leaves them at their global default, so grid_agent.play must not rely on them.
    import os

    import grid_agent
    from transformers import AutoTokenizer, GenerationConfig

    tok = AutoTokenizer.from_pretrained(os.environ["LLM_AGENT_RL_MODEL"])
    model = tiny_model(vocab=len(tok))
    model.generation_config = GenerationConfig(do_sample=True, temperature=0.7, top_k=20, top_p=0.8,
                                               repetition_penalty=1.1)
    model.save_pretrained(tmp_path / "m")
    tok.save_pretrained(tmp_path / "m")
    replies = []
    for seed in range(3):
        loaded, tok2 = grid_agent.load(tmp_path / "m", "cpu", torch.float32)
        torch.manual_seed(seed)
        replies.append([e.replies for e in grid_agent.play(loaded, tok2, [((0, 0), (2, 2)), ((4, 4), (0, 1))],
                                                            max_new_tokens=3)])
    assert replies[0] == replies[1] == replies[2]
