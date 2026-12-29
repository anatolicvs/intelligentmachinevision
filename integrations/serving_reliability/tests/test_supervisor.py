"""The supervisor state machine with a simulated clock. No process, no socket."""

import pytest

from integrations.serving_reliability.supervisor import (
    BACKOFF, FAILED, READY, STARTING, STOPPED, Rules, SupervisorCore)


def kinds(core):
    return [kind for _, kind in core.events]


def ready_core(rules=Rules()):
    core = SupervisorCore(rules)
    assert core.step(0.0, alive=False, probe=None) == ["spawn"]
    assert core.step(0.1, alive=True, probe="ok") == []
    assert core.state == READY
    return core


def test_start_waits_for_ready():
    core = SupervisorCore()
    assert core.state == STOPPED
    assert core.step(0.0, False, None) == ["spawn"]
    assert core.state == STARTING
    for t in (0.1, 0.2, 0.3):  # the model loads: the process lives, the probe says "not ready"
        assert core.step(t, True, "not_ready") == []
        assert core.step(t + 0.01, True, "fail") == []
        assert core.state == STARTING
    assert core.step(0.5, True, "ok") == []
    assert core.state == READY
    assert core.events == [(0.0, "spawn"), (0.5, "ready")]


def test_crash_is_seen_on_the_next_tick_and_restarts_at_once():
    core = ready_core()
    assert core.step(5.0, alive=False, probe=None) == []
    assert core.state == BACKOFF and core.events[-1] == (5.0, "exit_detected")
    assert core.step(5.02, False, None) == ["spawn"]  # first restart: no wait
    assert core.state == STARTING
    core.step(6.0, True, "ok")
    assert core.state == READY
    assert kinds(core) == ["spawn", "ready", "exit_detected", "spawn", "ready"]


def test_hang_needs_failed_probes_in_a_row():
    core = ready_core(Rules(fail_threshold=3))
    assert core.step(1.0, True, "fail") == []
    assert core.step(1.1, True, "fail") == []
    assert core.step(1.2, True, "ok") == []  # one good probe resets the count
    assert core.step(1.3, True, "fail") == []
    assert core.step(1.4, True, None) == []  # a tick without a probe changes nothing
    assert core.step(1.5, True, "fail") == []
    assert core.state == READY
    assert core.step(1.6, True, "fail") == ["kill"]
    assert core.state == BACKOFF and core.events[-1] == (1.6, "hang_detected")


def test_not_ready_counts_as_a_failed_probe_when_ready():
    core = ready_core(Rules(fail_threshold=2))
    assert core.step(1.0, True, "not_ready") == []
    assert core.step(1.1, True, "not_ready") == ["kill"]


def test_start_timeout_kills_and_retries():
    core = SupervisorCore(Rules(start_timeout_s=10.0))
    core.step(0.0, False, None)
    assert core.step(9.9, True, "not_ready") == []
    assert core.step(10.1, True, "not_ready") == ["kill"]
    assert core.state == BACKOFF and core.events[-1][1] == "start_timeout"


def test_exit_during_start():
    core = SupervisorCore()
    core.step(0.0, False, None)
    assert core.step(0.5, False, None) == []
    assert core.events[-1] == (0.5, "exit_during_start") and core.state == BACKOFF


def test_backoff_doubles_up_to_the_maximum():
    core = SupervisorCore(Rules(backoff_base_s=0.5, backoff_max_s=3.0))
    assert [core.backoff_delay(n) for n in range(6)] == [0.0, 0.5, 1.0, 2.0, 3.0, 3.0]


def test_backoff_delays_the_second_restart():
    core = ready_core(Rules(backoff_base_s=0.5))
    core.step(1.0, False, None)  # first loss
    assert core.step(1.0, False, None) == ["spawn"]
    core.step(1.2, False, None)  # the new process ends during its start: second loss
    assert core.state == BACKOFF
    assert core.step(1.6, False, None) == []  # 0.4 s after the loss: still waiting
    assert core.step(1.71, False, None) == ["spawn"]  # 0.5 s have passed


def test_crash_loop_ends_in_failed():
    rules = Rules(max_restarts=3, restart_window_s=60.0, backoff_base_s=0.1, backoff_max_s=0.1)
    core = SupervisorCore(rules)
    now, spawns = 0.0, 0
    for _ in range(200):
        actions = core.step(now, alive=False, probe=None)  # each new process ends at once
        spawns += actions.count("spawn")
        now += 0.05
        if core.state == FAILED:
            break
    assert core.state == FAILED
    assert spawns == 1 + rules.max_restarts
    assert kinds(core)[-1] == "gave_up"
    assert core.step(now + 100.0, False, None) == []  # FAILED is final


def test_old_restarts_leave_the_window():
    rules = Rules(max_restarts=2, restart_window_s=10.0)
    core = ready_core(rules)
    now = 1.0
    for _ in range(6):  # one crash every 20 s: never two inside the window
        core.step(now, False, None)
        assert core.state == BACKOFF
        assert core.step(now + 0.01, False, None) == ["spawn"]
        core.step(now + 1.0, True, "ok")
        assert core.state == READY
        now += 20.0
    assert "gave_up" not in kinds(core)


@pytest.mark.parametrize("probe", ["ok", "fail", "not_ready", None])
def test_failed_state_gives_no_action(probe):
    core = SupervisorCore(Rules(max_restarts=0))
    core.step(0.0, False, None)
    core.step(0.1, False, None)
    assert core.state == FAILED
    assert core.step(1.0, True, probe) == []
