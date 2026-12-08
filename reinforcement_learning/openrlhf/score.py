"""Score answers and preference pairs with three reward models and two language models (ours, evaluation step 2).

    python score.py responses --gen gen_NAME.jsonl --base BASE --policy POLICY --rm OUR_RM \
        --skywork SKYWORK --deberta DEBERTA --out score_NAME.jsonl
    python score.py pairs --pairs pairs_test.jsonl --rm OUR_RM --skywork SKYWORK --deberta DEBERTA --out pairs.jsonl

Reward models:
  rm        our reward model (trained in this lesson, the reward of the RL runs). Read with the OpenRLHF class
            (openrlhf/models/model.py:21), raw value, no normalization.
  skywork   Skywork/Skywork-Reward-V2-Qwen3-1.7B (Apache-2.0), judge 1, never used in training.
  deberta   OpenAssistant/reward-model-deberta-v3-large-v2 (MIT), judge 2, never used in training, other data.
Language models (responses mode only): log pi(y|x) of the policy and of the base model on the sampled answer
tokens. Their difference, summed over the answer, is one sample of KL(pi || pi_base).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from chat import rm_pair_text, rm_rollout_ids, strip_bos, user_turn

DEV = "cuda"


def batches(items: list, lengths: list[int], max_tokens: int):
    """Indices in batches of similar length; each batch holds at most max_tokens padded tokens."""
    order = sorted(range(len(items)), key=lambda i: lengths[i])
    batch, longest = [], 0
    for i in order:
        longest_new = max(longest, lengths[i])
        if batch and longest_new * (len(batch) + 1) > max_tokens:
            yield batch
            batch, longest_new = [], lengths[i]
        batch.append(i)
        longest = longest_new
    if batch:
        yield batch


def pad(seqs: list[list[int]], pad_id: int):
    n = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), n), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), n), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s)
        mask[i, : len(s)] = 1
    return ids.to(DEV), mask.to(DEV)


class OurRM:
    def __init__(self, path: str):
        from openrlhf.models import get_llm_for_sequence_regression
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = get_llm_for_sequence_regression(path, "reward", normalize_reward=False,
                                                     attn_implementation="sdpa", param_dtype="bf16").to(DEV).eval()

    @torch.no_grad()
    def score_ids(self, seqs: list[list[int]], max_tokens: int = 65536) -> list[float]:
        out = [0.0] * len(seqs)
        for b in batches(seqs, [len(s) for s in seqs], max_tokens):
            ids, mask = pad([seqs[i] for i in b], self.tok.pad_token_id)
            r = self.model(ids, mask).float().cpu().tolist()
            for i, v in zip(b, r):
                out[i] = v
        return out

    def score_conversations(self, convs: list[list[dict]]) -> list[float]:
        texts = [rm_pair_text(self.tok, c) for c in convs]
        return self.score_ids([self.tok(t, add_special_tokens=False)["input_ids"][:1024] for t in texts])


class Skywork:
    def __init__(self, path: str):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            path, dtype=torch.bfloat16, attn_implementation="sdpa", num_labels=1).to(DEV).eval()

    @torch.no_grad()
    def score(self, convs: list[list[dict]], max_tokens: int = 65536) -> list[float]:
        texts = [strip_bos(self.tok, self.tok.apply_chat_template(c, tokenize=False)) for c in convs]
        seqs = [self.tok(t, add_special_tokens=True)["input_ids"][:2048] for t in texts]
        out = [0.0] * len(seqs)
        for b in batches(seqs, [len(s) for s in seqs], max_tokens):
            ids, mask = pad([seqs[i] for i in b], self.tok.pad_token_id)
            r = self.model(input_ids=ids, attention_mask=mask).logits[:, 0].float().cpu().tolist()
            for i, v in zip(b, r):
                out[i] = v
        return out


class Deberta:
    def __init__(self, path: str):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).to(DEV).eval()

    @torch.no_grad()
    def score(self, questions: list[str], answers: list[str], batch: int = 64) -> list[float]:
        out = []
        for s in range(0, len(questions), batch):
            enc = self.tok(questions[s: s + batch], answers[s: s + batch], truncation=True, max_length=512,
                           padding=True, return_tensors="pt").to(DEV)
            out += self.model(**enc).logits[:, 0].float().cpu().tolist()
        return out


class LogProbs:
    """Sum of log pi(answer token | context) over the answer, teacher forced, float32 softmax."""

    def __init__(self, path: str):
        from transformers import AutoModelForCausalLM

        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16,
                                                          attn_implementation="sdpa").to(DEV).eval()

    @torch.no_grad()
    def answer_logps(self, prompts: list[list[int]], answers: list[list[int]], pad_id: int,
                     max_tokens: int = 16384) -> list[list[float]]:
        seqs = [p + a for p, a in zip(prompts, answers)]
        out: list[list[float]] = [[] for _ in seqs]
        for b in batches(seqs, [len(s) for s in seqs], max_tokens):
            ids, mask = pad([seqs[i] for i in b], pad_id)
            logits = self.model(input_ids=ids, attention_mask=mask).logits
            for row, i in enumerate(b):
                p, a = len(prompts[i]), len(answers[i])
                if a == 0:
                    continue
                lg = logits[row, p - 1: p - 1 + a].float()
                lp = torch.log_softmax(lg, dim=-1).gather(-1, ids[row, p: p + a].unsqueeze(-1)).squeeze(-1)
                out[i] = lp.cpu().tolist()
        return out


def responses(args) -> None:
    rows = [json.loads(line) for line in open(args.gen)]
    convs = [user_turn(r["prompt"]) + [{"role": "assistant", "content": r["response"]}] for r in rows]
    rm = OurRM(args.rm)
    # The RL reward: our reward model on prompt tokens + generated tokens, as in the rollouts.
    rm_scores = rm.score_ids([rm_rollout_ids(r["prompt_ids"], r["response_ids"]) for r in rows])
    pad_id = rm.tok.pad_token_id
    del rm
    sky = Skywork(args.skywork)
    sky_scores = sky.score(convs)
    del sky
    deb = Deberta(args.deberta)
    deb_scores = deb.score([r["prompt"] for r in rows], [r["response"] for r in rows])
    del deb
    torch.cuda.empty_cache()
    kl = [0.0] * len(rows)
    if args.policy and Path(args.policy).resolve() != Path(args.base).resolve():
        pol = LogProbs(args.policy)
        lp_pol = pol.answer_logps([r["prompt_ids"] for r in rows], [r["response_ids"] for r in rows], pad_id)
        del pol
        torch.cuda.empty_cache()
        base = LogProbs(args.base)
        lp_base = base.answer_logps([r["prompt_ids"] for r in rows], [r["response_ids"] for r in rows], pad_id)
        kl = [sum(a) - sum(b) for a, b in zip(lp_pol, lp_base)]
    with open(args.out + ".part", "w") as f:  # renamed at the end: a stopped job leaves no half file
        for r, s1, s2, s3, k in zip(rows, rm_scores, sky_scores, deb_scores, kl):
            f.write(json.dumps({"policy": r["policy"], "prompt_id": r["prompt_id"], "sample": r["sample"],
                                "len": len(r["response_ids"]), "truncated": r["finish_reason"] == "length",
                                "rm": s1, "skywork": s2, "deberta": s3, "kl": k}) + "\n")
    Path(args.out + ".part").replace(args.out)
    print(f"[score] {len(rows)} answers of {rows[0]['policy']} -> {args.out}")


def pairs(args) -> None:
    rows = [json.loads(line) for line in open(args.pairs)]
    if args.limit:
        rows = rows[: args.limit]
    chosen = [r["chosen"] for r in rows]
    rejected = [r["rejected"] for r in rows]
    out = {"prompt_id": [r["prompt_id"] for r in rows]}
    rm = OurRM(args.rm)
    out["rm"] = (rm.score_conversations(chosen), rm.score_conversations(rejected))
    del rm
    sky = Skywork(args.skywork)
    out["skywork"] = (sky.score(chosen), sky.score(rejected))
    del sky
    deb = Deberta(args.deberta)
    q = [c[0]["content"] for c in chosen]
    out["deberta"] = (deb.score(q, [c[-1]["content"] for c in chosen]), deb.score(q, [c[-1]["content"] for c in rejected]))
    with open(args.out + ".part", "w") as f:
        for i, pid in enumerate(out["prompt_id"]):
            f.write(json.dumps({"prompt_id": pid, **{k: {"chosen": out[k][0][i], "rejected": out[k][1][i]}
                                                     for k in ("rm", "skywork", "deberta")}}) + "\n")
    Path(args.out + ".part").replace(args.out)
    print(f"[score] {len(rows)} held-out pairs -> {args.out}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="mode", required=True)
    a = sub.add_parser("responses")
    a.add_argument("--gen", required=True)
    a.add_argument("--base", required=True)
    a.add_argument("--policy", default="")
    b = sub.add_parser("pairs")
    b.add_argument("--pairs", required=True)
    b.add_argument("--limit", type=int, default=0)
    for p in (a, b):
        p.add_argument("--rm", required=True)
        p.add_argument("--skywork", required=True)
        p.add_argument("--deberta", required=True)
        p.add_argument("--out", required=True)
    args = ap.parse_args()
    responses(args) if args.mode == "responses" else pairs(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
