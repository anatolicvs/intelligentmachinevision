"""Two GSM8K rewards for the GRPO-against-GDPO run (ours).

verl's GSM8K scorer (verl/experimental/reward_loop/reward_score/gsm8k.py, commit da2978e) gives one number:
1.0 if the text after the last "#### " equals the reference answer, else 0.0. Format and correctness are one reward.
GDPO needs two or more rewards. This file splits them:

  accuracy_reward  the last number of the answer equals the reference. The number comes from verl's flexible
                   extraction (extract_solution(method="flexible")); then commas, "$" and a final "." go away.
                   verl's flexible score compares the raw text, so "1,234" or "is 7." count as wrong there
                   (gsm8k.py:38 and :69 at da2978e). A correctness reward must not depend on such format details.
  format_reward    1.0 if the answer ends with a line "#### NUMBER", else 0.0

The score that GRPO sees is the sum. GDPO reads the two keys (algorithm.gdpo_reward_keys).
verl loads this file in each reward worker through reward.custom_reward_function.path.
"""

from __future__ import annotations

import re

# The last line of the answer is "#### NUMBER" (with optional spaces and a final period).
FORMAT_RE = re.compile(r"####\s*-?[0-9][0-9,]*(?:\.[0-9]+)?\s*\.?\s*$")
REWARD_KEYS = ("accuracy_reward", "format_reward")


def format_reward(solution_str: str) -> float:
    """1.0 if the answer ends with the line "#### NUMBER"."""
    return 1.0 if FORMAT_RE.search(solution_str.strip()) else 0.0


def normalize_number(text: str | None) -> str | None:
    """"1,234." -> "1234"; "$5" -> "5"; None stays None."""
    if text is None:
        return None
    text = text.replace(",", "").replace("$", "").rstrip(".")
    return text or None


def accuracy_reward(solution_str: str, ground_truth: str, extract_solution=None) -> float:
    """1.0 if the last number of the answer (verl's flexible extraction, normalized) equals the reference.

    extract_solution: verl's function; the Kaggle notebook passes the one it loads from the upstream text.
    """
    if extract_solution is None:
        from verl.experimental.reward_loop.reward_score.gsm8k import extract_solution
    answer = normalize_number(extract_solution(solution_str, method="flexible"))
    return 1.0 if answer is not None and answer == normalize_number(str(ground_truth)) else 0.0


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs) -> dict:
    """The custom reward function of verl: a dict with "score" and one entry for each reward."""
    acc = accuracy_reward(solution_str, ground_truth)
    fmt = format_reward(solution_str)
    return {"score": acc + fmt, "accuracy_reward": acc, "format_reward": fmt}
