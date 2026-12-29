"""Text formats of the lesson (ours). Each one copies the format of the pinned OpenRLHF commit 83b31ec.

- A prompt goes through the chat template of the policy as one user turn with the generation prompt
  (openrlhf/datasets/prompts_dataset.py:27-37) and then through the tokenizer without special tokens
  (openrlhf/utils/agent.py:220-222).
- The trained reward model reads one token sequence: prompt tokens plus answer tokens. It takes the value at the last
  token of the attention mask (openrlhf/models/model.py:214 and :235). In training, a pair is the chat template of the
  whole conversation, right-stripped of newlines, with the EOS token at the end (openrlhf/datasets/reward_dataset.py:25,
  :141-143 and :166).
"""

from __future__ import annotations


def user_turn(prompt: str) -> list[dict]:
    return [{"role": "user", "content": prompt}]


def prompt_text(tokenizer, prompt: str) -> str:
    """The prompt string that OpenRLHF gives to vLLM."""
    return tokenizer.apply_chat_template(user_turn(prompt), tokenize=False, add_generation_prompt=True)


def prompt_ids(tokenizer, prompt: str) -> list[int]:
    return tokenizer(prompt_text(tokenizer, prompt), add_special_tokens=False)["input_ids"]


def rm_pair_text(tokenizer, conversation: list[dict]) -> str:
    """One side of a preference pair, as the reward model sees it in training."""
    text = tokenizer.apply_chat_template(conversation, tokenize=False).rstrip("\n")
    if not text.endswith(tokenizer.eos_token):
        text += " " + tokenizer.eos_token
    return text


def rm_rollout_ids(prompt_token_ids: list[int], response_token_ids: list[int]) -> list[int]:
    """The sequence that the reward model scores in an RL rollout: prompt tokens, then the generated tokens."""
    return list(prompt_token_ids) + list(response_token_ids)


def strip_bos(tokenizer, text: str) -> str:
    """The Skywork-Reward-V2 model card removes a leading BOS token after the chat template."""
    bos = getattr(tokenizer, "bos_token", None)
    if bos and text.startswith(bos):
        return text[len(bos):]
    return text
