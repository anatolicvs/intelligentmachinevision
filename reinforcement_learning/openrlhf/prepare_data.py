"""Cut the UltraFeedback preference data (HuggingFaceH4/ultrafeedback_binarized, MIT) into the files of the lesson.

    $OPENRLHF_ROOT/venv/bin/python reinforcement_learning/openrlhf/prepare_data.py

Output in $OPENRLHF_ROOT/data (default $IMV_DATA/openrlhf/data), one JSON object per line:

    pairs_train.jsonl    N_PAIRS pairs of train_prefs: training data of the reward model and of DPO
    pairs_test.jsonl     all usable pairs of test_prefs: held-out pairwise accuracy of the reward models
    prompts_train.jsonl  N_RL_PROMPTS prompts of train_prefs, disjoint from pairs_train: RL rollouts
    prompts_eval.jsonl   N_EVAL_PROMPTS prompts of test_prefs: the held-out evaluation of all policies
    data_card.json       counts, filters, seeds and the pinned data set commit

A pair or prompt passes the filters when its token count (Qwen2.5 chat template) is at most the limit, the chosen
and rejected answers differ, the chosen score is higher than the rejected score, and (for the test files) the prompt
text does not occur in train_prefs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from pathlib import Path

DATASET = "HuggingFaceH4/ultrafeedback_binarized"
DATASET_SHA = "3949bf5f8c17c394422ccfab0c31ea9c20bdeb85"
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_SHA = "7ae557604adf67be50417f59c2c2f167def9a775"


def prompt_key(text: str) -> str:
    """Normalized prompt text, the key of the train/test overlap check."""
    return " ".join(text.split()).lower()


def usable_pair(row: dict) -> bool:
    """The preference is strict and the two answers differ."""
    chosen, rejected = row["chosen"][-1]["content"], row["rejected"][-1]["content"]
    return row["score_chosen"] > row["score_rejected"] and chosen.strip() != rejected.strip() and chosen.strip() != ""


def chat_tokens(tok, messages: list[dict], generation_prompt: bool = False) -> int:
    """Token count of the chat-template text of `messages`.

    We tokenize the text. In transformers 5, `apply_chat_template(..., tokenize=True)` returns a dict, and the length
    of that dict is 2 for every input. Our first data cut used it, so no length limit worked (README, section 13).
    """
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=generation_prompt)
    return len(tok(text, add_special_tokens=False)["input_ids"])


def shuffled(n: int, seed: int) -> list[int]:
    order = list(range(n))
    random.Random(seed).shuffle(order)
    return order


def pick(order: list[int], ok, count: int, skip: set[int] = frozenset()) -> list[int]:
    """The first `count` indices of `order` that are not in `skip` and pass `ok`."""
    out = []
    for i in order:
        if len(out) == count:
            break
        if i not in skip and ok(i):
            out.append(i)
    return out


def write_jsonl(path: Path, rows) -> str:
    h = hashlib.sha256()
    with path.open("w") as f:
        for r in rows:
            line = json.dumps(r, ensure_ascii=False) + "\n"
            f.write(line)
            h.update(line.encode())
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pairs", type=int, default=30000, help="training pairs (reward model and DPO)")
    ap.add_argument("--rl-prompts", type=int, default=16384, help="RL prompts, disjoint from the training pairs")
    ap.add_argument("--eval-prompts", type=int, default=2000, help="held-out evaluation prompts (at most; all that pass the filters)")
    ap.add_argument("--max-pair-tokens", type=int, default=1024, help="limit for prompt plus answer")
    ap.add_argument("--max-prompt-tokens", type=int, default=256, help="limit for an RL or evaluation prompt")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    root = Path(os.environ.get("OPENRLHF_ROOT", Path(os.environ.get("IMV_DATA", Path.home() / "imv_data")) / "openrlhf"))
    os.environ.setdefault("HF_HOME", str(root / "hf_home"))
    import datasets
    from transformers import AutoTokenizer

    out = root / "data"
    out.mkdir(parents=True, exist_ok=True)
    ds = datasets.load_dataset(DATASET, revision=DATASET_SHA)
    train, test = ds["train_prefs"], ds["test_prefs"]
    tok = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_SHA)

    def pair_fits(row) -> bool:
        return max(chat_tokens(tok, row["chosen"]), chat_tokens(tok, row["rejected"])) <= args.max_pair_tokens

    def prompt_fits(row) -> bool:
        # the prompt as vLLM gets it: one user turn plus the generation prompt (chat.prompt_ids)
        return chat_tokens(tok, [{"role": "user", "content": row["prompt"]}], True) <= args.max_prompt_tokens

    train_keys = {prompt_key(p) for p in train["prompt"]}
    order = shuffled(len(train), args.seed)
    pair_idx = pick(order, lambda i: usable_pair(train[i]) and pair_fits(train[i]), args.pairs)
    used_prompts = {prompt_key(train[i]["prompt"]) for i in pair_idx}
    rl_idx = pick(order, lambda i: prompt_key(train[i]["prompt"]) not in used_prompts and prompt_fits(train[i]),
                  args.rl_prompts, skip=set(pair_idx))

    test_ok = [i for i in range(len(test)) if prompt_key(test[i]["prompt"]) not in train_keys]
    pair_test_idx = [i for i in test_ok if usable_pair(test[i]) and pair_fits(test[i])]
    eval_idx = pick([test_ok[j] for j in shuffled(len(test_ok), args.seed + 1)], lambda i: prompt_fits(test[i]),
                    args.eval_prompts)

    def pair_row(r):
        return {"prompt_id": r["prompt_id"], "chosen": r["chosen"], "rejected": r["rejected"],
                "score_chosen": r["score_chosen"], "score_rejected": r["score_rejected"]}

    sha = {
        "pairs_train.jsonl": write_jsonl(out / "pairs_train.jsonl", (pair_row(train[i]) for i in pair_idx)),
        "pairs_test.jsonl": write_jsonl(out / "pairs_test.jsonl", (pair_row(test[i]) for i in pair_test_idx)),
        "prompts_train.jsonl": write_jsonl(out / "prompts_train.jsonl",
                                           ({"prompt_id": train[i]["prompt_id"], "prompt": train[i]["prompt"]}
                                            for i in rl_idx)),
        "prompts_eval.jsonl": write_jsonl(out / "prompts_eval.jsonl",
                                          ({"prompt_id": test[i]["prompt_id"], "prompt": test[i]["prompt"]}
                                           for i in eval_idx)),
    }
    card = {
        "dataset": DATASET, "dataset_sha": DATASET_SHA, "license": "mit", "tokenizer": MODEL,
        "tokenizer_sha": MODEL_SHA, "seed": args.seed,
        "source_rows": {"train_prefs": len(train), "test_prefs": len(test)},
        "test_prompts_also_in_train": len(test) - len(test_ok),
        "limits": {"max_pair_tokens": args.max_pair_tokens, "max_prompt_tokens": args.max_prompt_tokens},
        "rows": {"pairs_train": len(pair_idx), "pairs_test": len(pair_test_idx), "prompts_train": len(rl_idx),
                 "prompts_eval": len(eval_idx)},
        "sha256": sha,
    }
    (out / "data_card.json").write_text(json.dumps(card, indent=1) + "\n")
    print(json.dumps(card, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
