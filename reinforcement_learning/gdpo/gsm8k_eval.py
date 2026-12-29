"""Score a model on the GSM8K test split with the three upstream rewards (ours; runs in the GDPO GSM8K environment).

The upstream recipe has no test evaluation (`do_eval: false` in recipes/Qwen2.5-1.5B-Instruct/gdpo_gsm8k/config.yaml).
This script adds one. It imports the system prompt and the three reward functions from the installed upstream
module `open_r1.gsm8k` (third_party/GDPO commit 4ad86b4, trl-GDPO/open-r1/src/open_r1/gsm8k.py:54-125) and calls
them unchanged, so the test score uses the same rules as the training reward. It copies none of that code.

Decoding: vLLM, the chat template of the model, at most 1024 new tokens (max_completion_length of the recipe).
An answer ends at an end token of the model's generation_config.json, or at an --extra-stop token. The base model
lists <|im_end|> and <|endoftext|>; the models that TRL saves list only <|im_end|>.
  greedy   temperature 0, one answer for each question
  sampled  temperature 1.0 (the default of the TRL trainer during training), SAMPLES answers for each question
Intervals: 95 % normal. For the sampled answers, the unit is the question (the mean of its SAMPLES answers).
Seeds: answer i of question q gets the seed SEED + q * SAMPLES + i. With one seed for all questions, vLLM 0.8.5 gives
answer i of every question the same seed SEED + i (vllm/v1/engine/parallel_sampling.py, _get_child_sampling_params).
Then all questions share SAMPLES random streams, and the sampled mean depends on those few streams: the base model
scored 0.236 with 4 answers and 0.310 with 16 answers on the same GPU. --shared-seed keeps that behavior for checks.

Usage (GDPO GSM8K environment, one GPU):
  python reinforcement_learning/gdpo/gsm8k_eval.py --model Qwen/Qwen2.5-1.5B-Instruct --label base --out base.json
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import io
import json
import math
import time


def _mean_ci(values: list[float]) -> dict:
    n = len(values)
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / (n - 1) if n > 1 else 0.0
    half = 1.96 * math.sqrt(var / n)
    return {"mean": mean, "ci95_normal": [mean - half, mean + half], "n": n}


def _question_ci(values: list[float], n: int) -> dict:
    """Mean of all answers; the interval treats the n answers of one question as one unit (their mean), because
    the answers to one question are not independent."""
    if n == 1:
        return _mean_ci(values)
    assert len(values) % n == 0, "each question needs n answers"
    res = _mean_ci([sum(values[i:i + n]) / n for i in range(0, len(values), n)])
    res["questions"], res["n"] = res["n"], len(values)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="model folder or Hub id (offline cache)")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="first N test questions only (0: all 1319)")
    ap.add_argument("--samples", type=int, default=4, help="sampled answers for each question at temperature 1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-memory", type=float, default=0.85)
    ap.add_argument("--shared-seed", action="store_true",
                    help="one seed for all questions (the vLLM default with a seed): answer i of each question uses seed+i")
    ap.add_argument("--extra-stop", action="append", default=[],
                    help="special token that also ends an answer, e.g. '<|endoftext|>' (repeatable). Default: only "
                         "the end tokens of the model's generation_config.json")
    args = ap.parse_args()

    from datasets import load_dataset
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    with contextlib.redirect_stdout(io.StringIO()):  # the module loads the train split at import
        from open_r1 import gsm8k as up

    test = load_dataset("openai/gsm8k", "main")["test"]
    if args.limit:
        test = test.select(range(args.limit))
    questions = list(test["question"])
    answers = [up.extract_hash_answer(a) for a in test["answer"]]
    prompts = [[{"role": "system", "content": up.SYSTEM_PROMPT}, {"role": "user", "content": q}] for q in questions]

    tok = AutoTokenizer.from_pretrained(args.model)
    texts = [tok.apply_chat_template(p, tokenize=False, add_generation_prompt=True) for p in prompts]
    llm = LLM(model=args.model, gpu_memory_utilization=args.gpu_memory, max_model_len=512 + 1024, seed=args.seed)
    stop_ids = [tok.convert_tokens_to_ids(t) for t in args.extra_stop]
    assert all(isinstance(i, int) and i != tok.unk_token_id for i in stop_ids), "unknown --extra-stop token"
    try:
        from transformers import GenerationConfig
        eos_config = GenerationConfig.from_pretrained(args.model).eos_token_id
    except OSError:
        eos_config = None

    def score(outputs, n: int) -> dict:
        completions, rep_prompts, rep_answers = [], [], []
        for p, a, out in zip(prompts, answers, outputs):
            for o in out.outputs[:n]:
                completions.append([{"role": "assistant", "content": o.text}])
                rep_prompts.append(p)
                rep_answers.append(a)
        with contextlib.redirect_stdout(io.StringIO()):  # correctness_reward_func prints one example
            rewards = {
                "correctness": up.correctness_reward_func(rep_prompts, completions, rep_answers),
                "int": up.int_reward_func(completions),
                "format": up.format_reward_func(completions),
            }
        lengths = [len(o.token_ids) for out in outputs for o in out.outputs[:n]]
        res = {k: _question_ci(v, n) for k, v in rewards.items()}
        res["all_three"] = _question_ci([float(c * i * f) for c, i, f in zip(*rewards.values())], n)
        # Does vLLM put the stop token into token_ids? TRL 0.18 finds the end of a completion only by
        # completion_ids == tokenizer.eos_token_id (grpo_trainer.py, is_eos).
        last = [o.token_ids[-1] if len(o.token_ids) else -1 for out in outputs for o in out.outputs[:n]]
        res["last_token_is_eos_fraction"] = sum(t == tok.eos_token_id for t in last) / len(last)
        res["finish_reason_stop_fraction"] = sum(
            o.finish_reason == "stop" for out in outputs for o in out.outputs[:n]) / len(last)
        # Which token ended the answers, and how many answers hold the padding token (<|endoftext|> for Qwen2.5)
        names = collections.Counter(tok.convert_ids_to_tokens(t) if t >= 0 else "" for t in last)
        res["last_token_top"] = {k: v / len(last) for k, v in names.most_common(3)}
        res["pad_token_in_completion_fraction"] = sum(
            tok.pad_token_id in o.token_ids for out in outputs for o in out.outputs[:n]) / len(last)
        res["completion_tokens_mean"] = sum(lengths) / len(lengths)
        res["truncated_fraction"] = sum(x >= 1024 for x in lengths) / len(lengths)
        if n == 1:  # one 0/1 value per question, in test-set order: for paired comparisons of two models
            res["per_question"] = {k: [int(x) for x in v] for k, v in rewards.items()}
        else:  # mean over the questions of answer i: equal up to noise if the answers have their own seeds
            res["by_answer_index"] = {k: [sum(v[i::n]) / (len(v) // n) for i in range(n)] for k, v in rewards.items()}
        return res

    t0 = time.time()
    greedy = llm.generate(texts, SamplingParams(temperature=0.0, max_tokens=1024, stop_token_ids=stop_ids or None))
    t1 = time.time()
    def sampling(seed: int) -> SamplingParams:
        return SamplingParams(temperature=1.0, top_p=1.0, n=args.samples, max_tokens=1024, seed=seed,
                              stop_token_ids=stop_ids or None)

    if args.shared_seed:
        sampled = llm.generate(texts, sampling(args.seed))
    else:
        sampled = llm.generate(texts, [sampling(args.seed + q * args.samples) for q in range(len(texts))])
    t2 = time.time()
    result = {
        "label": args.label,
        # A Hub id stays. A local folder keeps only its last two parts: no machine paths in the result file.
        "model": args.model if not args.model.startswith("/") else "local:" + "/".join(args.model.rstrip("/").split("/")[-2:]),
        "questions": len(questions),
        "eos_token_id_generation_config": eos_config,
        "extra_stop": dict(zip(args.extra_stop, stop_ids)),
        "seeding": "shared" if args.shared_seed else "one seed for each answer",
        "greedy": score(greedy, 1),
        "sampled": {"temperature": 1.0, "samples_per_question": args.samples, **score(sampled, args.samples)},
        "seconds": {"greedy": round(t1 - t0, 1), "sampled": round(t2 - t1, 1)},
        "example": {"question": questions[0], "answer": answers[0], "greedy_completion": greedy[0].outputs[0].text},
    }
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)
    g = {k: v for k, v in result["greedy"].items() if k != "per_question"}
    print(
        f"[gsm8k_eval] {args.label}: greedy correctness {g['correctness']['mean']:.4f} int {g['int']['mean']:.4f} "
        f"format {g['format']['mean']:.4f} on {len(questions)} questions"
    )


if __name__ == "__main__":
    main()
