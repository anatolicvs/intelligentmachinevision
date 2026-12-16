"""Tests of the LLM agent lesson (ours, Apache-2.0): the task, the advantages, the token bookkeeping, one update.

The advantage tests use numbers worked out by hand in the comments. The model tests use a tiny random Qwen2
network on the CPU. Two tests need the Qwen2.5 tokenizer: set LLM_AGENT_RL_MODEL to the local model folder,
otherwise they are skipped.
"""

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import agent_rl as ar  # noqa: E402
from grid_task import GridEpisode, manhattan, optimal_reply, parse_move, sample_instances  # noqa: E402
from reference import gae, kl_k3, ppo_clip_loss  # noqa: E402  (reinforcement_learning/openrlhf/reference.py)

MODEL = os.environ.get("LLM_AGENT_RL_MODEL")
needs_tokenizer = pytest.mark.skipif(not MODEL, reason="LLM_AGENT_RL_MODEL is not set")


# The task -------------------------------------------------------------------------------------------------------
def test_expert_reaches_the_goal_in_the_shortest_path():
    for start, goal in sample_instances(np.random.default_rng(0), 200, 5):
        ep = GridEpisode(5, start, goal)
        while not ep.done:
            ep.step(optimal_reply(ep.pos, goal))
        assert ep.success and ep.reward == 1.0 and ep.turns == manhattan(start, goal)


def test_budget_invalid_reply_and_border():
    ep = GridEpisode(5, (0, 0), (0, 2), slack=2)            # 2 steps needed, 4 allowed
    assert "border" in ep.step("up")                         # off the grid: no move, one step used
    assert ep.pos == (0, 0) and ep.steps_left == 3
    ep.step("down"), ep.step("up")
    assert ep.step("left") is None and ep.done and not ep.success  # 4 steps used: the budget is gone
    ep = GridEpisode(5, (2, 2), (0, 0))
    assert ep.step("go north") is None and ep.invalid and ep.reward == 0.0


def test_parse_move():
    assert parse_move(" Up.") == "up" and parse_move("RIGHT") == "right"
    assert parse_move("up, left") is None and parse_move("") is None


def test_instances_keep_the_minimum_distance():
    assert all(manhattan(s, g) >= 2 for s, g in sample_instances(np.random.default_rng(1), 500, 5))


# Advantages -----------------------------------------------------------------------------------------------------
def test_group_advantages_by_hand():
    # Group 1 rewards (1, 0, 0, 0): mean 0.25, population std sqrt(0.25 * 0.75) = 0.4330127.
    #   A = (0.75, -0.25, -0.25, -0.25) / 0.4330127 = (1.7320508, -0.5773503, -0.5773503, -0.5773503).
    # Group 2 rewards (1, 1, 0, 0): mean 0.5, std 0.5, A = (1, 1, -1, -1). Group 3: equal rewards, A = 0.
    a = ar.group_advantages(torch.tensor([1., 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 1]), 4)
    expect = [1.7320508, -0.5773503, -0.5773503, -0.5773503, 1, 1, -1, -1, 0, 0, 0, 0]
    assert a.numpy() == pytest.approx(np.array(expect), abs=1e-5)


@pytest.mark.parametrize("lam, expect", [(1.0, [0.8, 0.5, 0.1]), (0.0, [0.3, 0.4, 0.1]), (0.5, [0.525, 0.45, 0.1])])
def test_gae_monte_carlo_td_and_between(lam, expect):
    # Three action tokens with V = (0.2, 0.5, 0.9), reward 1 at the last token, gamma 1.
    # lam = 1: A_t = G - V_t = 1 - V_t (Monte Carlo). lam = 0: A_t = r_t + V_{t+1} - V_t (one-step TD):
    #   (0 + 0.5 - 0.2, 0 + 0.9 - 0.5, 1 + 0 - 0.9) = (0.3, 0.4, 0.1).
    # lam = 0.5: A_2 = 0.1, A_1 = 0.4 + 0.5 * 0.1 = 0.45, A_0 = 0.3 + 0.5 * 0.45 = 0.525.
    mask = torch.ones(1, 3)
    r = ar.terminal_rewards(torch.tensor([1.0]), mask)
    adv, ret = gae(torch.tensor([[0.2, 0.5, 0.9]]), r, mask, 1.0, lam)
    assert adv[0].numpy() == pytest.approx(np.array(expect), abs=1e-6)
    assert (ret - adv)[0].numpy() == pytest.approx(np.array([0.2, 0.5, 0.9]), abs=1e-6)


def test_gae_ignores_padding_after_a_short_episode():
    # Episode 2 has one action token; its row is padded. The padding must not change its advantage 1 - 0.4.
    mask = torch.tensor([[1., 1, 1], [1, 0, 0]])
    r = ar.terminal_rewards(torch.tensor([0.0, 1.0]), mask)
    assert r.tolist() == [[0, 0, 0], [1, 0, 0]]
    adv, _ = gae(torch.tensor([[0.2, 0.5, 0.9], [0.4, 7.0, 7.0]]), r, mask, 1.0, 0.95)
    assert adv[1, 0].item() == pytest.approx(0.6) and adv[1, 1:].abs().sum().item() == 0


def test_clipped_surrogate_and_kl_by_hand():
    # ratio e^0.405465 = 1.5, A = +1, eps 0.2: loss = -min(1.5, 1.2) = -1.2. ratio 0.5, A = -1: -min(-0.5, -0.8) = 0.8.
    lp, old = torch.tensor([[math.log(1.5), math.log(0.5)]]), torch.zeros(1, 2)
    loss = ppo_clip_loss(lp, old, torch.tensor([[1.0, -1.0]]), torch.ones(1, 2), 0.2, 0.2)
    assert loss.item() == pytest.approx((-1.2 + 0.8) / 2)
    # k3 = e^d - d - 1 with d = log p_ref - log p: 0 when equal, > 0 otherwise.
    assert kl_k3(torch.tensor([-1.0, -1.0]), torch.tensor([-1.0, -2.0])).tolist() == pytest.approx(
        [0.0, math.exp(-1) + 1 - 1])


# Token bookkeeping ----------------------------------------------------------------------------------------------
def test_pad_batch_selects_only_generated_tokens():
    t1 = ar.Trajectory([5, 6, 7], None)
    t1.ids += [8, 9, 10, 11, 12]
    t1.act += [1, 1, 0, 0, 1]          # turn 1: 8, 9; environment: 10, 11; turn 2: 12
    t2 = ar.Trajectory([5, 6], None)
    t2.ids += [3]
    t2.act += [1]
    ids, attn, sel, cmask = ar.pad_batch([t1, t2], pad_id=0)
    assert ids[1].tolist() == [5, 6, 3, 0, 0, 0, 0, 0] and attn[1].sum() == 3
    # sel[j] marks position j whose next token j + 1 is an action
    assert sel[0].nonzero().squeeze(-1).tolist() == [2, 3, 6] and sel[1].nonzero().squeeze(-1).tolist() == [1]
    assert cmask.tolist() == [[1, 1, 1], [1, 0, 0]]
    flat = torch.tensor([10., 11, 12, 20])
    assert ar.to_compact(flat, cmask).tolist() == [[10, 11, 12], [20, 0, 0]]


def tiny_model(vocab=100, seed=0):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128)
    return Qwen2ForCausalLM(cfg).eval()


def test_action_logprobs_equal_the_full_softmax():
    model = tiny_model()
    ids = torch.randint(0, 100, (2, 9), generator=torch.Generator().manual_seed(1))
    attn = torch.ones_like(ids)
    attn[1, 7:] = 0
    sel = torch.zeros(2, 8, dtype=torch.bool)
    sel[0, [1, 4, 5]] = True
    sel[1, [0, 6]] = True
    got = ar.action_logprobs(model, ids, attn, sel)
    with torch.no_grad():
        full = torch.log_softmax(model(input_ids=ids, attention_mask=attn).logits.float(), -1)
    want = torch.cat([full[0, [1, 4, 5]].gather(-1, ids[0, [2, 5, 6]][:, None]).squeeze(-1),
                      full[1, [0, 6]].gather(-1, ids[1, [1, 7]][:, None]).squeeze(-1)])
    assert got.detach().numpy() == pytest.approx(want.numpy(), abs=1e-5)


# With the real tokenizer ----------------------------------------------------------------------------------------
@needs_tokenizer
def test_rollout_tokens_equal_the_chat_template():
    # The token sequence that rollout() builds (prompt, reply tokens, environment tokens) decodes to the chat
    # template of the same conversation, so training sees exactly the text format of the base model.
    from transformers import AutoTokenizer

    from grid_task import system_prompt

    tok = AutoTokenizer.from_pretrained(MODEL)
    ep = GridEpisode(5, (3, 1), (0, 1))
    msgs = [{"role": "system", "content": system_prompt(5)}, {"role": "user", "content": ep.first_observation()}]
    ids = tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), add_special_tokens=False)["input_ids"]
    for reply in ["up", "up"]:
        ids += tok(reply + "<|im_end|>", add_special_tokens=False)["input_ids"]
        obs = ep.step(reply)
        msgs.append({"role": "assistant", "content": reply})
        msgs.append({"role": "user", "content": obs})
        ids += tok(f"\n<|im_start|>user\n{obs}<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]
    assert tok.decode(ids) == tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@needs_tokenizer
@pytest.mark.parametrize("method", ["grpo", "ppo"])
def test_two_updates_of_a_tiny_model(tmp_path, method):
    # The whole loop on the CPU: a tiny random model with the Qwen2.5 vocabulary and tokenizer.
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = tiny_model(vocab=len(tok))
    model.generation_config.pad_token_id = tok.pad_token_id
    model.save_pretrained(tmp_path / "m")
    tok.save_pretrained(tmp_path / "m")
    ar.main(["--method", method, "--model", str(tmp_path / "m"), "--out", str(tmp_path / method), "--updates", "2",
             "--starts", "2", "--group", "2", "--minibatch", "2", "--micro", "2", "--eval-every", "2",
             "--eval-episodes", "4", "--max-new-tokens", "3"])
    rows = [json.loads(line) for line in open(tmp_path / method / "log.jsonl")]
    assert [r["kind"] for r in rows] == ["eval", "train", "train", "eval"]
    assert all(math.isfinite(r["pg_loss"]) for r in rows if r["kind"] == "train")
    assert (tmp_path / method / "examples.json").exists()


# Weights --------------------------------------------------------------------------------------------------------
def test_state_digest_reads_each_bit():
    a, b = {"w": torch.zeros(2, 2), "b": torch.ones(1)}, {"b": torch.ones(1), "w": torch.zeros(2, 2)}
    assert ar.state_digest(a) == ar.state_digest(b)   # the order of the names does not matter
    b["w"][1, 1] = 1e-45                              # the smallest float32 number
    assert ar.state_digest(a) != ar.state_digest(b)


@needs_tokenizer
def test_saved_policy_reads_back_and_plays_the_same(tmp_path):
    # --save-weights writes bfloat16. The released loader (grid_agent.py) must play the same evaluation episodes as
    # the training code, and two runs with --deterministic must give the same weights.
    import grid_agent
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    tiny_model(vocab=len(tok)).save_pretrained(tmp_path / "m")
    tok.save_pretrained(tmp_path / "m")
    try:
        for k in "ab":
            ar.main(["--method", "grpo", "--model", str(tmp_path / "m"), "--out", str(tmp_path / k), "--updates", "1",
                     "--starts", "2", "--group", "2", "--minibatch", "2", "--micro", "2", "--eval-every", "1",
                     "--eval-episodes", "200", "--max-new-tokens", "3", "--lr", "1e-3", "--deterministic",
                     "--save-weights", str(tmp_path / f"hub_{k}" / "grpo"), "--tag", k])
    finally:
        torch.use_deterministic_algorithms(False)
    a, b = (json.loads((tmp_path / k / "weights.json").read_text()) for k in "ab")
    assert a == b and a["digests"][0]["policy_sha256"] != a["digests"][1]["policy_sha256"]
    model, tok2 = grid_agent.load(grid_agent.fetch(str(tmp_path / "hub_a"), "grpo"), "cpu", torch.bfloat16)
    again = grid_agent.evaluate(model, tok2, "fixed", max_new_tokens=3)
    assert [int(c) for c in again["outcomes"]] == a["saved"]["eval"]["successes"]
    assert again["mean_turns"] == pytest.approx(a["saved"]["eval"]["turns"])


def test_all_pairs_of_the_grid():
    # 25 cells: 25 * 24 ordered pairs, minus 80 ordered neighbour pairs (40 edges of the 5 x 5 grid, two directions).
    import grid_agent

    assert len(grid_agent.pairs("all")) == 25 * 24 - 80 == 520
    assert set(grid_agent.pairs("fixed")) <= set(grid_agent.pairs("all"))
