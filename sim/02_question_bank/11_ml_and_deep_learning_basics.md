# ML and Deep Learning Basics

*New bank, added 2026-09-10 after a frequency sweep of 2026 interview lists. Plain-language answers, ordered by how often each question is asked.*

**How interviewers probe this area.** Almost every ML loop opens here: overfitting, bias-variance, gradient descent, normalization, attention, metrics. These were missing from the original banks and are among the most frequently asked questions in 2026 ML interview lists. Keep answers short, with one formula each.

**Legend:** 🔥🔥🔥 asked constantly · 🔥🔥 common · 🔥 deep cut · 🆕 added in the 2026-09-10 update. Answer shape: say the answer in one sentence, explain why, put a number on it, name the trade-off. See [00_most_asked_index.md](00_most_asked_index.md) for the cross-topic study order.

## Study order (most asked first)

| How often | Question | Level |
|---|---|---|
| 🔥🔥🔥 | [Q1. What is overfitting, how do you spot it, and how do you fix it?](#q1) | Junior |
| 🔥🔥🔥 | [Q2. Explain the bias-variance trade-off.](#q2) | Junior |
| 🔥🔥🔥 | [Q3. Explain gradient descent: batch vs mini-batch vs SGD, and what Adam adds.](#q3) | Junior |
| 🔥🔥🔥 | [Q4. How does batch normalization work? When would you use layer norm instead?](#q4) | Junior |
| 🔥🔥🔥 | [Q5. What are vanishing and exploding gradients, and how do you fix them?](#q5) | Junior |
| 🔥🔥🔥 | [Q6. Explain attention and the transformer. Why divide by √d?](#q6) | Junior |
| 🔥🔥🔥 | [Q7. Precision, recall, F1, ROC-AUC: when does each matter?](#q7) | Junior |
| 🔥🔥🔥 | [Q10. Your model's accuracy is low. What do you do first?](#q10) | Junior |
| 🔥🔥 | [Q8. How do you handle an imbalanced dataset?](#q8) | Junior |
| 🔥🔥 | [Q9. MSE vs cross-entropy: which loss when? And why does MSE fail for multimodal actions?](#q9) | Junior |
| 🔥🔥 | [Q11. Training loss goes NaN. How do you debug it?](#q11) | Junior |
| 🔥🔥 | [Q12. Transfer learning and fine-tuning: how do you adapt a pretrained model? What is LoRA?](#q12) | Junior |
| 🔥🔥 | [Q13. What is data leakage, and how do you split data correctly for robot episodes?](#q13) | Junior |

---

## 🔥🔥🔥 Asked constantly

*Shows up in most robotics/ML loops or was reported verbatim at robot-learning companies.*

<a id="q1"></a>

### Q1. What is overfitting, how do you spot it, and how do you fix it?

**🔥🔥🔥 Asked constantly** · Junior · Reported: Top-10 ML question · 🆕 added 2026-09-10

> [!TIP]
> **30-second answer.** Overfitting is memorizing the training data instead of learning the pattern. You spot it when training loss keeps falling while validation loss rises. Fix it with more or more varied data, augmentation, regularization (weight decay, dropout), early stopping, or a smaller model.

> [!NOTE]
> **Picture it.** A student who memorizes last year's exam answers and fails when the questions change.

**Key points**

- Always keep a held-out validation set, and a test set you touch once.
- For robots: validation loss is a weak proxy. Pick checkpoints by rollout success (robomimic: best-val-loss checkpoints were 50-100% worse).
- Underfitting is the opposite: both losses stay high.

> [!CAUTION]
> **Don't say:** Only saying "add dropout" without mentioning data or validation.

![Overfitting in one picture](diagrams/bias.svg)

*Training error keeps falling; validation error falls, bottoms out, then rises as the model starts memorizing. Stop (or regularize) near the bottom of the validation curve.*

---

<a id="q2"></a>

### Q2. Explain the bias-variance trade-off.

**🔥🔥🔥 Asked constantly** · Junior · Reported: Top-10 ML question · 🆕 added 2026-09-10

> [!TIP]
> **30-second answer.** Bias is error from a model too simple to capture the pattern (underfitting). Variance is error from a model so flexible it follows noise in the training set (overfitting). Adding capacity lowers bias and raises variance; the sweet spot minimizes total error on new data.

> [!NOTE]
> **Picture it.** Darts: bias is consistently hitting the same wrong spot; variance is darts scattered all over.

**Key points**

- Expected error = bias² + variance + irreducible noise.
- Fixes for high variance: more data, regularization, ensembles. For high bias: bigger model, better features.
- Big deep nets can show "double descent": bigger can generalize better again with enough data.

**Formula**

```text
E[(y − ŷ)²] = Bias² + Variance + σ²
```

> [!CAUTION]
> **Don't say:** Mixing up which one is under- vs overfitting.

---

<a id="q3"></a>

### Q3. Explain gradient descent: batch vs mini-batch vs SGD, and what Adam adds.

**🔥🔥🔥 Asked constantly** · Junior · Reported: OpenAI · Snap · 🆕 added 2026-09-10

> [!TIP]
> **30-second answer.** Gradient descent steps the weights opposite to the gradient of the loss. Full-batch uses all data per step (accurate, slow); SGD uses one example (noisy, fast); mini-batch is the practical middle. Momentum averages past gradients to smooth the path. Adam also scales each parameter's step by a running estimate of its gradient size, so it needs less tuning.

> [!NOTE]
> **Picture it.** Walking downhill in fog: take a step in the steepest direction you can feel; momentum is keeping your running speed.

**Key points**

- Learning rate is the most important hyperparameter; use warmup + decay schedules.
- AdamW decouples weight decay from the adaptive step, the usual default for transformers.
- Mini-batch noise can help escape sharp minima.

**Formula**

```text
θ ← θ − η·∇L(θ)     Adam: θ ← θ − η·m̂/(√v̂ + ε)
```

> [!CAUTION]
> **Don't say:** Not knowing why the learning rate is critical.

---

<a id="q4"></a>

### Q4. How does batch normalization work? When would you use layer norm instead?

**🔥🔥🔥 Asked constantly** · Junior · Reported: Nvidia · Apple · 🆕 added 2026-09-10

> [!TIP]
> **30-second answer.** BatchNorm normalizes each feature using the mean and variance of the current mini-batch, then applies a learned scale and shift. It stabilizes and speeds up training. At test time it uses running averages. LayerNorm normalizes across features within one example instead, so it doesn't depend on batch size. That's why transformers and RL critics use it.

> [!NOTE]
> **Picture it.** Grading on a curve per class (batch norm) versus each student's scores relative to their own average (layer norm).

**Key points**

- BatchNorm breaks with tiny batches and behaves differently in train vs eval mode (a classic bug).
- LayerNorm critics are one of RLPD's stability tricks.
- Implement BN forward in NumPy is a common live-coding ask (see Live coding).

**Formula**

```text
x̂ = (x − μ_B)/√(σ²_B + ε),   y = γ·x̂ + β
```

> [!CAUTION]
> **Don't say:** Forgetting the train/eval difference or the learned γ, β.

---

<a id="q5"></a>

### Q5. What are vanishing and exploding gradients, and how do you fix them?

**🔥🔥🔥 Asked constantly** · Junior · Reported: FAANG ML lists · 🆕 added 2026-09-10

> [!TIP]
> **30-second answer.** Backprop multiplies many per-layer derivatives. If they're mostly below 1 the gradient shrinks to nothing (early layers stop learning); if above 1 it blows up. Fixes: ReLU-family activations, careful initialization (He/Xavier), normalization layers, residual connections, gradient clipping, and gated RNNs (LSTM/GRU).

> [!NOTE]
> **Picture it.** A message whispered down a long line of people: it either fades to nothing or gets exaggerated.

**Key points**

- Sigmoid/tanh saturate: derivative ≤ 0.25 for sigmoid.
- Residual connections give gradients a straight path back (ResNet).
- Clip gradient norm for RL and transformers.

> [!CAUTION]
> **Don't say:** Only naming ReLU without the multiplication-through-depth reason.

---

<a id="q6"></a>

### Q6. Explain attention and the transformer. Why divide by √d?

**🔥🔥🔥 Asked constantly** · Junior · Reported: Tesla (with backward) · 🆕 added 2026-09-10

> [!TIP]
> **30-second answer.** Each token makes a query, a key, and a value. Its output is a weighted average of all values, where weights are the softmax of query-key dot products. Multi-head attention runs several of these in parallel. Dividing by √d keeps dot products from growing with dimension, which would push softmax into a saturated, tiny-gradient regime.

> [!NOTE]
> **Picture it.** At a party, you (the query) scan everyone's name tags (keys) and listen most to the people most relevant to you (their values).

**Key points**

- Cost is O(n²) in sequence length.
- Transformer block: attention + MLP, each with residual + LayerNorm.
- Position must be added (positional encodings) because attention is order-blind.
- ViTs apply this to image patches; VLAs to image, text, and action tokens.

**Formula**

```text
Attention(Q,K,V) = softmax(QKᵀ/√d)·V
```

> [!CAUTION]
> **Don't say:** Can't write the formula or explain the scaling.

---

<a id="q7"></a>

### Q7. Precision, recall, F1, ROC-AUC: when does each matter?

**🔥🔥🔥 Asked constantly** · Junior · Reported: Top ML lists · 🆕 added 2026-09-10

> [!TIP]
> **30-second answer.** Precision: of what you flagged, how much was right. Recall: of what was really there, how much you caught. F1 is their harmonic mean. ROC-AUC measures ranking quality across all thresholds but can look great on very imbalanced data; use precision-recall curves there. Pick the metric from the cost of each mistake.

> [!NOTE]
> **Picture it.** A fishing net: precision is how much of your catch is fish, not boots; recall is how many of the lake's fish you caught.

**Key points**

- Robot safety detector: prioritize recall (don't miss a collision).
- Auto-accepting rollouts as training data: prioritize precision (a false "success" poisons data).
- Report a confusion matrix, not one number.

**Formula**

```text
P = TP/(TP+FP)   R = TP/(TP+FN)   F1 = 2PR/(P+R)
```

> [!CAUTION]
> **Don't say:** Quoting accuracy on imbalanced data.

---

<a id="q10"></a>

### Q10. Your model's accuracy is low. What do you do first?

**🔥🔥🔥 Asked constantly** · Junior · Reported: Pinterest · 🆕 added 2026-09-10

> [!TIP]
> **30-second answer.** Look at the data before the model. Check labels and a sample of failures, confirm train and test come from the same distribution, check for leakage or bugs in preprocessing, then compare train vs validation error to tell bias from variance. Slice errors by condition to find where it fails. Only then change architecture.

> [!NOTE]
> **Picture it.** If the car won't start, check for fuel before rebuilding the engine.

**Key points**

- Overfit a tiny batch first: if it can't, it's a bug.
- Compare to a simple baseline.
- For robots: watch the rollout videos and build a failure taxonomy.

> [!CAUTION]
> **Don't say:** Jumping straight to a bigger model or hyperparameter search.

---

## 🔥🔥 Common

*Regularly asked for robot-learning roles; expect several of these.*

<a id="q8"></a>

### Q8. How do you handle an imbalanced dataset?

**🔥🔥 Common** · Junior · Reported: Top ML lists · 🆕 added 2026-09-10

> [!TIP]
> **30-second answer.** First use the right metric (precision-recall, per-class recall). Then rebalance: resample (oversample rare, undersample common), weight the loss by class, or use focal loss. Collecting more of the rare class is often the best fix. Tune the decision threshold for the cost you care about.

> [!NOTE]
> **Picture it.** If 99% of emails aren't spam, a filter that never flags anything is 99% "accurate" and useless.

**Key points**

- Robotics version: failure modes and rare recoveries are the minority class.
- Per-goal sampling weights fix goal imbalance in multitask BC.
- Don't oversample before the train/val split (leakage).

> [!CAUTION]
> **Don't say:** Reporting accuracy and calling it done.

---

<a id="q9"></a>

### Q9. MSE vs cross-entropy: which loss when? And why does MSE fail for multimodal actions?

**🔥🔥 Common** · Junior · 🆕 added 2026-09-10

> [!TIP]
> **30-second answer.** MSE fits continuous targets and assumes a single Gaussian; cross-entropy fits categories. MSE's best answer is the average of the targets. If demos go around an obstacle both left and right, the average goes straight into it. That's why robot policies use mixture, diffusion, flow, or discretized (cross-entropy) action heads.

> [!NOTE]
> **Picture it.** Half the drivers swerve left and half swerve right; the "average driver" hits the tree.

**Key points**

- argmin_a E[‖a − a*‖²] = E[a*|s]: the conditional mean.
- L1 predicts the median; slightly more robust.
- Same effect makes idle pauses pull a policy toward "do nothing".

> [!CAUTION]
> **Don't say:** Using MSE on multimodal data without noticing.

---

<a id="q11"></a>

### Q11. Training loss goes NaN. How do you debug it?

**🔥🔥 Common** · Junior · Reported: RL engineer lists · 🆕 added 2026-09-10

> [!TIP]
> **30-second answer.** Find the first step it happens. Usual causes: learning rate too high, exploding gradients, log(0) or divide-by-zero (add eps), bad input data (NaN/inf in the batch), or fp16 overflow. Fixes: lower LR, gradient clipping, eps guards, assert finite inputs, anomaly detection in PyTorch, loss scaling for mixed precision.

> [!NOTE]
> **Picture it.** Tracing a blown fuse back to the first appliance that sparked.

**Key points**

- `torch.autograd.set_detect_anomaly(True)` for the op that produced it.
- Check normalization stats: a zero std produces inf.
- In RL: reward scale and value targets outside the critic's range.

> [!CAUTION]
> **Don't say:** Restarting with a new seed and hoping.

---

<a id="q12"></a>

### Q12. Transfer learning and fine-tuning: how do you adapt a pretrained model? What is LoRA?

**🔥🔥 Common** · Junior · Reported: CV & ML lists · 🆕 added 2026-09-10

> [!TIP]
> **30-second answer.** Start from a model pretrained on lots of data and train it further on your task. With little data, freeze most layers and train a new head; with more, unfreeze more with a small learning rate. LoRA freezes the original weights and learns small low-rank update matrices, so fine-tuning a 3-7B model fits on one GPU and won't wreck the base model.

> [!NOTE]
> **Picture it.** Hiring an experienced chef and teaching them your menu instead of training someone who's never cooked.

**Key points**

- LoRA: W + B·A with rank r ≪ d; few % of parameters.
- Watch catastrophic forgetting: mix in some original-domain data.
- VLA fine-tuning often LoRAs the backbone and fully trains the action head.

**Formula**

```text
W' = W + B·A,   B ∈ R^{d×r}, A ∈ R^{r×k}
```

> [!CAUTION]
> **Don't say:** Fine-tuning everything with a big learning rate on 50 examples.

---

<a id="q13"></a>

### Q13. What is data leakage, and how do you split data correctly for robot episodes?

**🔥🔥 Common** · Junior · Reported: Top ML lists · 🆕 added 2026-09-10

> [!TIP]
> **30-second answer.** Leakage is when information from the test set sneaks into training, so your score is fake. For robot data, split by episode (never by frame), and ideally by scene, object, or operator, because neighboring frames are near-duplicates. Fit normalization stats on training data only.

> [!NOTE]
> **Picture it.** Studying with the answer key accidentally stapled to the practice exam.

**Key points**

- Frame-level random splits make validation look great and mean nothing.
- Hold out whole environments to measure generalization.
- Dedup before splitting.

> [!CAUTION]
> **Don't say:** Random frame-level splits on video or trajectory data.

---

## 60-second cheat sheet

1. **Q1. What is overfitting, how do you spot it, and how do you fix it?** Overfitting is memorizing the training data instead of learning the pattern.
2. **Q2. Explain the bias-variance trade-off.** Bias is error from a model too simple to capture the pattern (underfitting). `E[(y − ŷ)²] = Bias² + Variance + σ²`
3. **Q3. Explain gradient descent: batch vs mini-batch vs SGD, and what Adam…** Gradient descent steps the weights opposite to the gradient of the loss. `θ ← θ − η·∇L(θ)`
4. **Q4. How does batch normalization work?** BatchNorm normalizes each feature using the mean and variance of the current mini-batch, then applies a learned scale and shift. `x̂ = (x − μ_B)/√(σ²_B + ε),`
5. **Q5. What are vanishing and exploding gradients, and how do you fix them?** Backprop multiplies many per-layer derivatives.
6. **Q6. Explain attention and the transformer. Why divide by √d?** Each token makes a query, a key, and a value. `Attention(Q,K,V) = softmax(QKᵀ/√d)·V`
7. **Q7. Precision, recall, F1, ROC-AUC: when does each matter?** Precision: of what you flagged, how much was right. `P = TP/(TP+FP)`
8. **Q10. Your model's accuracy is low. What do you do first?** Look at the data before the model.
9. **Q8. How do you handle an imbalanced dataset?** First use the right metric (precision-recall, per-class recall).
10. **Q9. MSE vs cross-entropy: which loss when?** MSE fits continuous targets and assumes a single Gaussian; cross-entropy fits categories.
11. **Q11. Training loss goes NaN. How do you debug it?** Find the first step it happens.
12. **Q12. Transfer learning and fine-tuning: how do you adapt a pretrained model?** Start from a model pretrained on lots of data and train it further on your task. `W' = W + B·A,`
13. **Q13. What is data leakage, and how do you split data correctly for robot…** Leakage is when information from the test set sneaks into training, so your score is fake.

## Sources

Question selection and frequency: [Skild AI interview guide (techinterview.org)](https://www.techinterview.org/post/3233477142/skild-ai-interview-guide/) · [Interviewing at Figure, 1X, Boston Dynamics, 2026 (techinterview.org)](https://www.techinterview.org/post/3233475397/interviewing-ai-robotics-companies-2026-figure-1x-boston-dynamics/) · [Top ML interview questions (Exponent)](https://www.tryexponent.com/blog/top-machine-learning-interview-questions) · [Top deep learning interview questions (Exponent)](https://www.tryexponent.com/blog/top-deep-learning-interview-questions) · [NVIDIA ML engineer loop (interview101)](https://www.interview101.com/interviews/nvidia/machine-learning-engineer) · [Waymo interview process (Exponent)](https://www.tryexponent.com/blog/waymo-interview-process) · [RL engineer questions (index.dev)](https://www.index.dev/interview-questions/reinforcement-learning-engineer) · [MLOps interview questions (DataCamp)](https://www.datacamp.com/blog/mlops-interview-questions) · [40 robotics interview questions (MentorCruise)](https://mentorcruise.com/questions/robotics/) · [40 computer vision interview questions (MentorCruise)](https://mentorcruise.com/questions/computervision/) · [25 robotics engineer questions (Final Round AI)](https://www.finalroundai.com/blog/robotics-engineer-interview-questions) · [ML robotics interview prep (GitHub)](https://github.com/BarisYazici/ml_robotics_interview_prep) · [VLA robot data survey (Label Studio)](https://labelstud.io/blog/vla-robot-data-problem/). Answers are standard textbook material (e.g. Hartley & Zisserman for multi-view geometry; Goodfellow et al. for deep learning), tied to this role where relevant.
