---
license: apache-2.0
base_model: Qwen/Qwen2.5-0.5B-Instruct
library_name: transformers
pipeline_tag: text-classification
datasets:
- HuggingFaceH4/ultrafeedback_binarized
language:
- en
tags:
- reward-model
- rlhf
- bradley-terry
- openrlhf
---

# Qwen2.5-0.5B reward model (Bradley-Terry, OpenRLHF)

This reward model scores a chat: a user question and an assistant answer. A higher score means a better answer, in the sense of the preference pairs it learned from.
We trained it from `Qwen/Qwen2.5-0.5B-Instruct` on 30,000 UltraFeedback preference pairs with the Bradley-Terry loss of OpenRLHF.
It is the reward model behind [`anatolicvs/qwen2.5-0.5b-rlhf-openrlhf`](https://huggingface.co/anatolicvs/qwen2.5-0.5b-rlhf-openrlhf),
and part of an RLHF lesson in the [intelligentmachinevision repository](https://github.com/anatolicvs/intelligentmachinevision/blob/main/reinforcement_learning/openrlhf/README.md).

It is small, and it agrees with the held-out preference labels only 74 % of the time (below).
Use it to learn how reward models behave, not as the only reward of a real system.

## Results

| Item | Value |
|---|---|
| Held-out pairs | 1,621 pairs of `test_prefs` whose prompts do not occur in `train_prefs` |
| Pair accuracy | 0.737 (95 % bootstrap interval 0.716 to 0.758); a tie counts 0.5 |
| Same pairs, for comparison | Skywork-Reward-V2-Qwen3-1.7B: 0.800. OpenAssistant DeBERTa-v3-large-v2: 0.614 |
| Scores of the held-out answers | mean 1.40, standard deviation 1.32 (`mean` and `std` in `config.json`) |
| Training | 1 epoch on 30,000 pairs: 234 steps of 128 pairs, learning rate 9e-6, answers of at most 1,024 tokens |
| Hardware | 2 x NVIDIA L40S, 16.1 min of training (Slurm job 26185727) |

## How to use it

The weights load with the plain transformers class `Qwen2ForSequenceClassification` (one label).
Score the text of the Qwen chat template with the assistant answer and its `<|im_end|>` token, without the last newline.
That is the format of the training. The model reads the score at the last token.

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

repo = "anatolicvs/qwen2.5-0.5b-rm-openrlhf"
tok = AutoTokenizer.from_pretrained(repo)
rm = AutoModelForSequenceClassification.from_pretrained(repo, dtype=torch.float32).eval()

chat = [{"role": "user", "content": "Name a prime number."}, {"role": "assistant", "content": "Seven."}]
text = tok.apply_chat_template(chat, tokenize=False).rstrip("\n")  # ends with <|im_end|>
ids = tok(text, add_special_tokens=False, return_tensors="pt")
with torch.no_grad():
    print(rm(**ids).logits[0, 0].item())
```

The score is raw. OpenRLHF normalizes it with `mean` and `std` from `config.json` when `--reward.normalize_enable` is on.
With batches, pad on the right. The class reads the last token that is not the pad token.

## How we checked the export

OpenRLHF saves this model with `architectures: ["RewardModel"]`. Its weights are `model.*` and `score.weight`.
That is the layout of `Qwen2ForSequenceClassification`. We changed only `architectures`, `id2label` and `label2id` in `config.json`.
The staging tool scored 16 held-out answers two times, in float32 on CPU.
First with this folder and plain transformers, then with the reward model class of OpenRLHF on the original folder.
`openrlhf_record.json` holds the largest difference.

## License and data

| Item | License |
|---|---|
| This model | Apache-2.0, as the base model |
| Base model `Qwen/Qwen2.5-0.5B-Instruct` | Apache-2.0 |
| Data `HuggingFaceH4/ultrafeedback_binarized` | MIT. The preference labels come from GPT-4 ratings (Cui et al., 2023, arXiv 2310.01377) |
| Training code OpenRLHF | Apache-2.0 |

## Sources

- J. Hu et al., "OpenRLHF: An Easy-to-use, Scalable and High-performance RLHF Framework", arXiv 2405.11143.
- L. Ouyang et al., "Training language models to follow instructions with human feedback", arXiv 2203.02155.
- G. Cui et al., "UltraFeedback: Boosting Language Models with Scaled AI Feedback", arXiv 2310.01377.
