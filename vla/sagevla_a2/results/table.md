| model | reasoning | instructions | left | right | all | 95 % Wilson | nearest is goal | other goal | median ms per chunk (shared GPU) |
|---|---|---|---|---|---|---|---|---|---|
| SageVLA-A2 fine-tuned | none | train | 2/20 | 3/20 | 5/40 | 0.05 to 0.26 | 21 | 0 | 984.0 |
| SageVLA-A2 fine-tuned | none | paraphrase | 6/20 | 3/20 | 9/40 | 0.12 to 0.38 | 21 | 0 | 1588.4 |
| SageVLA-A2 fine-tuned | text | train | 3/20 | 3/20 | 6/40 | 0.07 to 0.29 | 21 | 0 | 2285.8 |
| SageVLA-A2 fine-tuned | text | paraphrase | 3/20 | 4/20 | 7/40 | 0.09 to 0.32 | 24 | 0 | 2138.2 |
| SageVLA-A2 base, zero-shot | none | train | 0/20 | 0/20 | 0/40 | 0.00 to 0.09 | 14 | 0 | 1685.0 |
| SageVLA-A2 base, zero-shot | none | paraphrase | 0/20 | 0/20 | 0/40 | 0.00 to 0.09 | 14 | 0 | 1574.9 |
| Nemotron-VLA vision | - | train | 0/20 | 1/20 | 1/40 | 0.00 to 0.13 | 20 | 1 | - |
| Nemotron-VLA vision | - | paraphrase | 0/20 | 4/20 | 4/40 | 0.04 to 0.23 | 19 | 0 | - |
| Nemotron-VLA state | - | train | 13/20 | 9/20 | 22/40 | 0.40 to 0.69 | 22 | 18 | - |
| Nemotron-VLA state | - | paraphrase | 16/20 | 4/20 | 20/40 | 0.35 to 0.65 | 22 | 18 | - |
| Nemotron-VLA state_centered | - | train | 20/20 | 20/20 | 40/40 | 0.91 to 1.00 | 40 | 0 | - |
| Nemotron-VLA state_centered | - | paraphrase | 20/20 | 0/20 | 20/40 | 0.35 to 0.65 | 20 | 20 | - |

| run | float type | reasoning | first chunk (ms) | median (ms) | p90 (ms) | GPU memory (GB) |
|---|---|---|---|---|---|---|
| base_bf16 | bfloat16 | none | 760.9 | 290.5 | 302.6 | 11.03 |
| base_bf16 | bfloat16 | text | 1084.0 | 1228.2 | 1314.8 | 11.03 |
| ft_bf16 | bfloat16 | none | 842.1 | 289.4 | 307.0 | 11.02 |
| ft_bf16 | bfloat16 | text | 774.7 | 985.8 | 1071.8 | 11.02 |
| ft_fp16 | float16 | none | 32097.5 | 393.8 | 395.5 | 11.21 |
| ft_fp16 | float16 | text | 1241.5 | 938.6 | 977.4 | 11.21 |

float16 against bfloat16, mode none: max |difference| 0.03464 rad, mean 0.00065 rad over 10 chunks; latency ratio 1.36

float16 against bfloat16, mode text: max |difference| 0.01001 rad, mean 0.00039 rad over 10 chunks; latency ratio 0.95

| batch per GPU | global batch | s per step | samples/s | peak GPU memory (GiB) | share of the GPU memory | ended well |
|---|---|---|---|---|---|---|
| 8 | 32 | 3.256 | 9.83 | 67.2 of 140.4 | 48 % | yes |
| 16 | 64 | 5.734 | 11.16 | 101.5 of 140.4 | 72 % | yes |
| 24 | 96 | 8.228 | 11.67 | 136.6 of 140.4 | 97 % | yes |

Choice: batch 16 per GPU (highest samples/s of the runs at or under 80% of the GPU memory).
Fine-tune: 15.88 samples/s (4.03 s per step of 64 samples, median of 108 log lines).
