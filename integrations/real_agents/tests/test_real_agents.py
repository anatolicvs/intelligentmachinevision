"""Tests against the upstream code and against independent computations."""
import copy
import random

import pytest
import torch

from integrations.real_agents import audit, paper_data, upstream
from integrations.real_agents.planner import run
from integrations.real_agents.reward import Reward, content_diff
from integrations.real_agents.tasks import UPSTREAM, draw_task, load_raw, load_tasks, parse
from integrations.real_agents.train import RL, advantages, clone, demonstrations, group_loss, reinforce, rollout
from integrations.real_agents.world import PERFECT, TOOLS, World, same_graph

torch.set_num_threads(1)
needs_upstream = pytest.mark.skipif(not (UPSTREAM / "benchmark").exists(), reason="submodule third_party/REAL")


@pytest.fixture(scope="module")
def tasks():
    return load_tasks()


@pytest.fixture(scope="module")
def small():
    """A cloned policy, and one batch of its episodes."""
    policy = clone(demonstrations(40, 0), 2, 0)
    worlds = [World(t, 0) for t in [draw_task(random.Random(k)) for k in range(4)] for _ in range(4)]
    batch, J = rollout(policy, worlds, torch.Generator().manual_seed(0), {})
    return policy, batch, J


@needs_upstream
def test_the_release_has_241_episodes(tasks):
    assert {f: sum(t.family == f for t in tasks) for f in paper_data.N} == paper_data.N


@needs_upstream
def test_scripted_agent_solves_each_episode_with_perfect_vision(tasks):
    score = upstream.main_file("agents/common.py").evaluate_world_graph
    for t in tasks:
        w = World(t, vision=PERFECT)
        assert run(w) and score(w.graph, t.goal_graph())


@needs_upstream
def test_our_score_equals_upstream_on_noisy_episodes(tasks):
    score = upstream.main_file("agents/common.py").evaluate_world_graph
    seen = set()
    for t in tasks[::3]:
        w = World(t, 5)
        run(w, ask=False, careful=False)
        assert w.success() == score(w.graph, t.goal_graph())
        seen.add(w.success())
    assert seen == {True, False}


@needs_upstream
def test_tool_names_equal_upstream():
    text = (UPSTREAM / "mcp_server/tools.py").read_text()
    names = {line.split('"')[1] for line in text.splitlines() if line.startswith('        name="')}
    assert names == set(TOOLS)


@needs_upstream
def test_diff_equals_upstream_reward_code(tasks):
    fn = upstream.rl_file("mcp_diff_reward").MCPDiffReward({})
    for t in tasks[::5]:
        a, b = t.initial_graph(), t.goal_graph()
        # Upstream cuts the suffix "_on_<receptacle>", so both sides use the asset id.
        ids = {i.name: i.oid for i in t.items}
        assert sorted(content_diff(a, b, ids.__getitem__)) == sorted(fn._compute_diff_list(a, b))


@needs_upstream
def test_ngrpo_advantage_equals_upstream():
    J = torch.randn(6, 8) * 3
    want = upstream.rl_file("ngrpo").compute_ngrpo_advantages(J)
    assert torch.allclose(advantages(J.flatten(), 8, "ngrpo"), want, atol=1e-5)


@needs_upstream
def test_upstream_category_reward_cannot_see_the_wrong_object():
    fam, doc = next((f, d) for f, d in load_raw() if d["episodes"][0]["benchmark_task_id"] == "FODP/verify_task_0")
    t, ep = parse(fam, doc), doc["episodes"][0]
    rival = next(i.name for i in t.items if i.place == t.src and i.name != t.target
                 and i.category == t.target_item.category)
    right, wrong = (audit.rollout(t, n) for n in (t.target, rival))
    assert not same_graph(wrong[-1][0], t.goal_graph())
    assert audit.upstream_return(t, ep, right, True) == audit.upstream_return(t, ep, wrong, True)
    assert audit.upstream_return(t, ep, right, False)[0] > audit.upstream_return(t, ep, wrong, False)[0] + 3


def test_reward_of_a_clean_episode_by_hand():
    t = next(t for k in range(99) if (t := draw_task(random.Random(k), "SUL")))
    w = World(t, vision=PERFECT)
    r = Reward(w)
    calls = [("navigate_to", t.src), ("find_objects", None), ("ask", None)]
    total = [r(w.step(*c)) for c in calls]
    # Four targets: visit twice, remove, add. Each match gives 1.5 and 2.0 / 4 of progress.
    assert total == pytest.approx([2.0, 0.0, 1.0])
    marker = next(m for m, n in w.markers.items() if n == t.target)
    assert r(w.step("pick", marker)) == pytest.approx(2.0 + 0.3 + 0.5 - 0.03)
    assert r(w.step("navigate_to", t.dest)) == pytest.approx(2.0 - 0.03)
    r(w.step("highlight_receptacles"))
    assert r(w.step("place", "1")) == pytest.approx(2.0 + 2.0 - 0.03)
    assert w.success() and not r.todo


def test_a_marker_is_valid_only_for_the_last_observation():
    t = draw_task(random.Random(3), "FODP")
    w = World(t)
    w.step("navigate_to", t.src)
    w.step("find_objects")
    w.step("navigate_to", t.dest)
    assert not w.step("pick", "1").ok


def test_gspo_and_grpo_share_the_first_gradient(small):
    """At ratio 1 both losses have the gradient of A_i * mean over tokens of log pi."""
    policy, batch, J = small
    adv, grads = advantages(J, 4), []
    old = tuple(x.detach() for x in batch.token_logp(batch.dists(policy)))
    for kind in ("sequence", "token"):
        policy.zero_grad()
        group_loss(batch, batch.dists(policy), old, adv, kind, 0.2).backward()
        grads.append(torch.cat([p.grad.flatten() for p in policy.parameters()]).clone())
    assert torch.allclose(*grads, atol=1e-6) and grads[0].norm() > 1e-3


def test_sequence_ratio_is_the_geometric_mean(small):
    policy, batch, J = small
    other = copy.deepcopy(policy)
    with torch.no_grad():
        for p in other.parameters():
            p.add_(0.02 * torch.randn_like(p))
        old, new = (batch.token_logp(batch.dists(p)) for p in (policy, other))
        adv = advantages(J, 4)
        got = group_loss(batch, batch.dists(other), old, adv, "sequence", 0.2).item()
        want = 0.0
        for i in range(batch.n):
            rows = (batch.episode == i).nonzero()[:, 0].tolist()
            ratios = [(new[0][k] - old[0][k]).exp().item() for k in rows]
            ratios += [(new[1][k] - old[1][k]).exp().item() for k in rows if batch.arg[k] >= 0]
            s = torch.tensor(ratios, dtype=torch.float64).prod().item() ** (1 / len(ratios))
            want -= min(s * adv[i].item(), min(max(s, 0.8), 1.2) * adv[i].item()) / batch.n
    assert got == pytest.approx(want, abs=1e-5)


def test_training_repeats_bit_for_bit(small):
    a, b = (reinforce(small[0], RL(steps=2, prompts=4), 1)[1] for _ in range(2))
    assert a == b


def test_published_percentages_are_whole_counts():
    assert paper_data.count("REAL 8B, SFT + RL", "SUL") == 37
    for m in paper_data.PERCENT:
        for f in paper_data.N:
            paper_data.count(m, f)


def test_fisher_against_scipy():
    stats = pytest.importorskip("scipy.stats")
    for a in ((37, 65, 35, 65), (37, 65, 24, 65), (3, 10, 9, 11)):
        k1, n1, k2, n2 = a
        assert paper_data.fisher(*a) == pytest.approx(stats.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1])
