"""Tests of the helpers in prepare_data.py, score.py, report.py and chat.py (ours)."""

import io
import json
import os
import re
import shutil
import subprocess
import tarfile
from pathlib import Path

import pytest

import prepare_data as P
import report as R
from chat import rm_pair_text, rm_rollout_ids, strip_bos, user_turn


def row(c, r, sc=8.0, sr=4.0, prompt="Q"):
    return {"prompt": prompt, "chosen": [{"role": "user", "content": prompt}, {"role": "assistant", "content": c}],
            "rejected": [{"role": "user", "content": prompt}, {"role": "assistant", "content": r}],
            "score_chosen": sc, "score_rejected": sr}


def test_prompt_key_normalizes_space_and_case():
    assert P.prompt_key("  Hello\n  World ") == P.prompt_key("hello world")


def test_usable_pair_needs_strict_preference_and_different_answers():
    assert P.usable_pair(row("a", "b"))
    assert not P.usable_pair(row("a", "b", sc=5.0, sr=5.0))  # tie
    assert not P.usable_pair(row(" a ", "a"))  # same answer
    assert not P.usable_pair(row("  ", "b"))  # empty chosen answer


def test_shuffled_is_seeded_and_pick_skips():
    assert P.shuffled(10, 0) == P.shuffled(10, 0) != P.shuffled(10, 1)
    assert sorted(P.shuffled(10, 0)) == list(range(10))
    assert P.pick([5, 4, 3, 2, 1, 0], lambda i: i % 2 == 0, 2, skip={4}) == [2, 0]
    assert P.pick([1, 2, 3], lambda i: True, 0) == []


def test_write_jsonl_hash(tmp_path):
    h = P.write_jsonl(tmp_path / "a.jsonl", [{"x": 1}, {"y": "ü"}])
    text = (tmp_path / "a.jsonl").read_text()
    assert text == '{"x": 1}\n{"y": "ü"}\n'
    import hashlib
    assert h == hashlib.sha256(text.encode()).hexdigest()


def test_score_batches_respect_token_budget():
    torch = pytest.importorskip("torch")  # noqa: F841
    import score as S
    lengths = [5, 100, 7, 60, 61, 3, 100]
    out = list(S.batches(list(range(7)), lengths, max_tokens=200))
    assert sorted(i for b in out for i in b) == list(range(7))
    for b in out:
        assert max(lengths[i] for i in b) * len(b) <= 200 or len(b) == 1
    # sorted by length 3,5,7 | 60,61 | 100,100: a fourth row of 60 tokens would pad to 4 * 60 = 240 > 200
    assert [set(b) for b in out] == [{5, 0, 2}, {3, 4}, {1, 6}]


def test_stage_windows_and_gpu_use(tmp_path):
    (tmp_path / "stages.jsonl").write_text(
        json.dumps({"job": "1", "stage": "prefs", "start": 1000, "end": 1100, "exit": 0}) + "\n")
    from datetime import datetime
    def ts(t):
        return datetime.fromtimestamp(t).strftime("%Y/%m/%d %H:%M:%S.000")
    lines = [f"{ts(t)}, {g}, {u}, {m}" for t, g, u, m in
             [(990, 0, 99, 1), (1010, 0, 50, 100), (1020, 0, 70, 300), (1010, 1, 10, 50), (1200, 1, 99, 9)]]
    (tmp_path / "gpu_monitor_1.csv").write_text("\n".join(lines) + "\nbad line\n")
    w = R.stage_windows(tmp_path)
    assert w["prefs"]["end"] == 1100
    g = R.gpu_use(tmp_path, w)["prefs"]
    assert g["gpu0"] == {"util_mean_pct": 60.0, "mem_mean_mib": 200, "mem_max_mib": 300, "samples": 2}
    assert g["gpu1"]["util_mean_pct"] == 10.0


def test_rm_rollout_ids_and_strip_bos():
    assert rm_rollout_ids([1, 2], [3]) == [1, 2, 3]

    class Tok:
        bos_token = "<s>"
    assert strip_bos(Tok(), "<s>hi") == "hi" and strip_bos(Tok(), "hi") == "hi"


QWEN = Path(os.environ.get("OPENRLHF_ROOT", "")) / "hf_home/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots" \
    / "7ae557604adf67be50417f59c2c2f167def9a775"


@pytest.mark.skipif(not (QWEN / "tokenizer_config.json").exists(), reason="Qwen tokenizer not downloaded")
def test_reward_model_sees_the_same_text_in_training_and_in_rollouts():
    """The training pair text (reward_dataset.py) and a rollout (prompt ids + generated ids up to <|im_end|>)
    give the same token sequence, so the reward model scores rollouts in its training format."""
    transformers = pytest.importorskip("transformers")
    from chat import prompt_ids
    tok = transformers.AutoTokenizer.from_pretrained(str(QWEN))
    conv = user_turn("Name a prime.") + [{"role": "assistant", "content": "Seven."}]
    train_text = rm_pair_text(tok, conv)
    assert train_text.endswith(tok.eos_token) and not train_text.endswith("\n")
    train_ids = tok(train_text, add_special_tokens=False)["input_ids"]
    rollout = rm_rollout_ids(prompt_ids(tok, "Name a prime."),
                             tok("Seven.", add_special_tokens=False)["input_ids"] + [tok.eos_token_id])
    assert rollout == train_ids


@pytest.mark.skipif(not (QWEN / "tokenizer_config.json").exists(), reason="Qwen tokenizer not downloaded")
def test_chat_tokens_counts_tokens_not_dict_keys():
    """Regression test: in transformers 5, len(apply_chat_template(..., tokenize=True)) is 2 (a dict with
    input_ids and attention_mask). Our first data cut used it, so every length limit passed."""
    transformers = pytest.importorskip("transformers")
    from chat import prompt_ids
    tok = transformers.AutoTokenizer.from_pretrained(str(QWEN))
    long_prompt = "word " * 600
    n = P.chat_tokens(tok, user_turn(long_prompt), generation_prompt=True)
    assert n == len(prompt_ids(tok, long_prompt)) > 600
    conv = user_turn("Q") + [{"role": "assistant", "content": "A " * 50}]
    assert P.chat_tokens(tok, conv) > 50


def test_dedupe_steps_keeps_the_latest_value_of_a_step():
    # steps 1 and 2 logged, then a resume from step 1 logs step 2 again
    series = [(1, 0.1, 10.0), (2, 0.2, 20.0), (2, 0.25, 50.0), (3, 0.3, 60.0)]
    assert R.dedupe_steps(series) == [(1, 0.1, 10.0), (2, 0.25, 50.0), (3, 0.3, 60.0)]


LESSON_DIR = Path(__file__).resolve().parents[1]
CLONE = LESSON_DIR.parents[1] / "third_party" / "OpenRLHF"


@pytest.mark.skipif(not (CLONE / ".git").exists() or shutil.which("patch") is None,
                    reason="needs the plain clone in third_party/OpenRLHF and the patch tool")
def test_patches_apply_to_the_pinned_commit(tmp_path):
    """install_env.sh applies patches/*.patch to a `git archive` of the pinned commit; each must apply cleanly."""
    commit = re.search(r"^UPSTREAM_COMMIT=(\w+)", (LESSON_DIR / "install_env.sh").read_text(), re.M).group(1)
    archive = subprocess.run(["git", "-C", str(CLONE), "archive", commit], capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(tmp_path, filter="data")
    patches = sorted((LESSON_DIR / "patches").glob("*.patch"))
    assert patches
    for p in patches:
        r = subprocess.run(["patch", "-d", str(tmp_path), "-p1", "--forward", "--dry-run"], stdin=open(p),
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr


def test_stage_windows_keep_the_window_that_did_work(tmp_path):
    rows = [{"job": "1", "stage": "prefs", "start": 0, "end": 462, "exit": 0},
            {"job": "2", "stage": "prefs", "start": 1000, "end": 1000, "exit": 0},
            {"job": "2", "stage": "eval", "start": 0, "end": 300, "exit": 1},
            {"job": "3", "stage": "eval", "start": 400, "end": 700, "exit": 0}]
    (tmp_path / "stages.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    w = R.stage_windows(tmp_path)
    assert w["prefs"]["job"] == "1" and w["eval"]["job"] == "3"
