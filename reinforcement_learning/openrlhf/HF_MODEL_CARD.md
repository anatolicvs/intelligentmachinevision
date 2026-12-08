---
license: apache-2.0
base_model: Qwen/Qwen2.5-0.5B-Instruct
library_name: transformers
pipeline_tag: text-generation
datasets:
- HuggingFaceH4/ultrafeedback_binarized
language:
- en
tags:
- rlhf
- openrlhf
- reinforce-plus-plus
- ppo
- dpo
---

# Qwen2.5-0.5B-Instruct after RLHF with REINFORCE++ (OpenRLHF)

This is `Qwen/Qwen2.5-0.5B-Instruct` after one round of RLHF.
We first trained a Bradley-Terry reward model on UltraFeedback preferences
([`anatolicvs/qwen2.5-0.5b-rm-openrlhf`](https://huggingface.co/anatolicvs/qwen2.5-0.5b-rm-openrlhf)).
Then we optimized the policy against it with REINFORCE++ ([arXiv 2501.03262](https://arxiv.org/abs/2501.03262)) in OpenRLHF 0.12.0.

The run belongs to an RLHF lesson in the [intelligentmachinevision repository](https://github.com/anatolicvs/intelligentmachinevision/blob/main/reinforcement_learning/openrlhf/README.md).
The lesson trains five policies under one evaluation protocol: DPO, PPO, two REINFORCE++ runs and an asynchronous REINFORCE++.
We fixed the selection rule before the evaluation: the best win rate under judge 1 goes to the Hub. This is that policy.

At 0.5 B parameters, trained on general chat questions, it is a model to study the RLHF pipeline with, not an assistant.
We did not test safety or factual accuracy.

## Results

We sampled 2 answers for each of 1,629 held-out prompts of the UltraFeedback test split.
Both models used temperature 1.0, top-p 1.0 and at most 512 new tokens.
Neither judge took part in training. Intervals are 95 % cluster bootstraps over prompts; a tie counts 0.5.

| Measure | This model | Base model |
|---|---:|---:|
| Win rate against the base model, judge 1 (Skywork-Reward-V2-Qwen3-1.7B) | 0.652 (0.635 to 0.668) | |
| Win rate, judge 2 (OpenAssistant DeBERTa-v3-large-v2) | 0.707 (0.692 to 0.722) | |
| Win rate, our reward model | 0.833 (0.820 to 0.846) | |
| Win rate, judge 1, answers of similar length only (1,255 of 3,258 pairs) | 0.645 (0.619 to 0.669) | |
| Mean answer length (tokens) | 231 | 291 |
| Answers cut at 512 tokens | 5.9 % | 31.4 % |
| KL to the base model, nats per answer | 16.1 (15.6 to 16.7) | 0 |

- Both outside judges prefer this model to its base, judge 2 more strongly than judge 1.
- The answers got shorter and far less often hit the token limit. Among answers of similar length the win rate stays at 0.645, so length alone does not explain the preference.
- Our own reward model gives the highest win rate. That is expected: the policy was optimized against it. The two outside judges are the fairer measure.

## Training

| Item | Value |
|---|---|
| Algorithm | REINFORCE++ with the KL to the base model in the reward (k1 estimate, coefficient 0.01) |
| Data | 8,192 UltraFeedback prompts, 2 episodes, 256 answers per step: 64 steps |
| Hardware | 4 x NVIDIA H200 NVL, 40 min (Slurm job 26185862) |

The [lesson README](https://github.com/anatolicvs/intelligentmachinevision/blob/main/reinforcement_learning/openrlhf/README.md) lists all five policies, the time split of one RL step and what failed along the way.

## How to use it

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "anatolicvs/qwen2.5-0.5b-rlhf-openrlhf"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, dtype="auto")
text = tok.apply_chat_template([{"role": "user", "content": "Explain RLHF in two sentences."}],
                               tokenize=False, add_generation_prompt=True)
ids = tok(text, return_tensors="pt", add_special_tokens=False)
out = model.generate(**ids, max_new_tokens=256, do_sample=False)
print(tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True))
```

The chat template, the tokenizer and the generation settings are those of the base model.

## Limits

- Reward models make mistakes, and a policy can learn to please them (reward hacking). Two independent reward models judged the answers; no person rated them.
- The evaluation covers 1,629 English chat questions. We did not test code, mathematics or safety.
- During training, vLLM cut answers at 512 new tokens, and the reward model scored the cut answer.
- Like its base model, it can state false facts.

## License and data

| Item | License |
|---|---|
| This model | Apache-2.0, as the base model |
| Base model `Qwen/Qwen2.5-0.5B-Instruct` | Apache-2.0 |
| Data `HuggingFaceH4/ultrafeedback_binarized` | MIT. The preference labels come from GPT-4 ratings (Cui et al., 2023, arXiv 2310.01377) |
| Judge 1 `Skywork/Skywork-Reward-V2-Qwen3-1.7B` (evaluation only) | Apache-2.0 |
| Judge 2 `OpenAssistant/reward-model-deberta-v3-large-v2` (evaluation only) | MIT |
| Training code OpenRLHF | Apache-2.0 |

## Sources

- J. Hu et al., "OpenRLHF: An Easy-to-use, Scalable and High-performance RLHF Framework", arXiv 2405.11143.
- J. Hu, J. K. Liu, H. Xu, W. Shen, "REINFORCE++: Stabilizing Critic-Free Policy Optimization with Global Advantage Normalization", arXiv 2501.03262.
- L. Ouyang et al., "Training language models to follow instructions with human feedback", arXiv 2203.02155.
- G. Cui et al., "UltraFeedback: Boosting Language Models with Scaled AI Feedback", arXiv 2310.01377.
- C. Y. Liu et al., "Skywork-Reward-V2", arXiv 2507.01352.
