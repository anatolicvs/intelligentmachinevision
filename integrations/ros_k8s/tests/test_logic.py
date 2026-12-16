# SPDX-License-Identifier: Apache-2.0
"""The rules of the node agent, without a process."""
import math

import pytest
from k8slab import logic


@pytest.mark.parametrize("text, value", [
    ("500m", 0.5), ("2", 2), ("64Mi", 64 * 2**20), ("1Gi", 2**30), ("1G", 1e9), ("7995408Ki", 7995408 * 1024),
    ("1e3", 1000), ("0.1", 0.1)])
def test_quantity(text, value):
    assert logic.quantity(text) == pytest.approx(value)


@pytest.mark.parametrize("text", ["", "abc", "5X", "1 Gi", "Mi"])
def test_quantity_refuses(text):
    with pytest.raises(ValueError):
        logic.quantity(text)


def test_allocatable_gives_the_number_of_the_upstream_example():
    """docs/Robotics_System_General.md: 7995408Ki capacity, 4Gi reserved, 5 % eviction -> 3482965601 bytes."""
    cpu, memory = logic.allocatable(4, 7995408 * 1024, 2, 4 * 2**30, 0.05)
    assert cpu == 2
    assert memory == pytest.approx(3482965601, abs=10)
    assert memory / 2**30 == pytest.approx(3.24, abs=0.01)      # not 4 GB: 4 GiB is the reserve


def test_expand():
    env = {"A": "1", "B_C": "x"}
    assert logic.expand("$(A)-$(B_C)", env) == "1-x"
    assert logic.expand("$(MISSING)", env) == "$(MISSING)"
    assert logic.expand("$$(A)", env) == "$(A)"
    assert logic.expand("$A ${A}", env) == "$A ${A}"             # that is the work of the shell


POD = {"metadata": {"name": "p", "namespace": "n", "uid": "u", "labels": {"app": "cam"}},
       "spec": {"nodeName": "robot-1"}, "status": {"podIP": "10.0.0.5"}}


def reader(data):
    def read(kind, name):
        if (kind, name) not in data:
            raise logic.MissingRef(name)
        return data[kind, name]
    return read


def test_env_order_later_wins():
    c = {"envFrom": [{"configMapRef": {"name": "a"}}, {"configMapRef": {"name": "b"}, "prefix": "P_"}],
         "env": [{"name": "X", "value": "own"}, {"name": "Y", "value": "$(X)-$(P_Z)"},
                 {"name": "IP", "valueFrom": {"fieldRef": {"fieldPath": "status.podIP"}}},
                 {"name": "APP", "valueFrom": {"fieldRef": {"fieldPath": "metadata.labels['app']"}}}]}
    env = logic.container_env(c, POD, {"X": "image"}, reader({("ConfigMap", "a"): {"X": "map"},
                                                              ("ConfigMap", "b"): {"Z": "9"}}))
    assert env == {"X": "own", "P_Z": "9", "Y": "own-9", "IP": "10.0.0.5", "APP": "cam"}


def test_env_missing_and_optional():
    read = reader({("ConfigMap", "a"): {}})
    ref = {"name": "a", "key": "k"}
    with pytest.raises(logic.MissingRef):
        logic.container_env({"env": [{"name": "E", "valueFrom": {"configMapKeyRef": ref}}]}, POD, {}, read)
    assert logic.container_env({"env": [{"name": "E", "valueFrom": {"configMapKeyRef": {**ref, "optional": True}}}],
                                "envFrom": [{"secretRef": {"name": "no", "optional": True}}]}, POD, {}, read) == {}


def test_backoff_doubles_to_five_minutes():
    b = logic.Backoff()
    assert [b.after_exit(1) for _ in range(8)] == [0, 10, 20, 40, 80, 160, 300, 300]
    assert b.after_exit(601) == 0           # ran longer than 10 minutes: start again
    assert b.after_exit(1) == 10


def test_probe_needs_consecutive_answers():
    p = logic.ProbeState(success_threshold=1, failure_threshold=3)
    assert p.answer(True) and p.state is True
    assert not p.answer(False) and not p.answer(False)
    assert not p.answer(True)               # one good answer resets the count
    assert not p.answer(False) and not p.answer(False) and p.state is True
    assert p.answer(False) and p.state is False


def test_probe_first_failures_before_any_success():
    p = logic.ProbeState(failure_threshold=2)
    assert not p.answer(False)
    assert p.answer(False) and p.state is False
    assert not p.answer(False)


@pytest.mark.parametrize("policy, states, done, phase", [
    ("Always", [(True, None)], True, "Running"), ("Always", [(False, 1)], True, "Running"),
    ("Never", [(False, 0)], True, "Succeeded"), ("Never", [(False, 1), (False, 0)], True, "Failed"),
    ("OnFailure", [(False, 1)], True, "Running"), ("OnFailure", [(False, 0)], True, "Succeeded"),
    ("Always", [(False, None)], True, "Pending"), ("Always", [(True, None)], False, "Pending"),
    ("Never", [(True, None), (False, 1)], True, "Running")])
def test_pod_phase(policy, states, done, phase):
    assert logic.pod_phase(policy, [{"running": r, "exit_code": e} for r, e in states], done) == phase


def test_condition_keeps_the_transition_time():
    old = [{"type": "Ready", "status": "False", "lastTransitionTime": "t0"}]
    assert logic.condition("Ready", False, old, "t1")["lastTransitionTime"] == "t0"
    assert logic.condition("Ready", True, old, "t1")["lastTransitionTime"] == "t1"
    assert logic.condition("Ready", True, [], "t1", reason="r")["reason"] == "r"


def test_addresses_do_not_come_back_at_once():
    used, last, seen = set(), 1, []
    for _ in range(3):
        a, last = logic.next_address("10.244.1.0/24", used, last)
        seen.append(a)
    assert seen == ["10.244.1.2", "10.244.1.3", "10.244.1.4"]      # free addresses, but the next one is taken
    a, last = logic.next_address("10.244.1.0/29", {"10.244.1.3"}, 2)
    assert a == "10.244.1.4"
    a, _ = logic.next_address("10.244.1.0/29", set(), 6)
    assert a == "10.244.1.2"
    with pytest.raises(RuntimeError):
        logic.next_address("10.244.1.0/29", {f"10.244.1.{i}" for i in range(2, 7)}, 2)


@pytest.mark.parametrize("dof, value", [(1, 12.7062), (2, 4.3027), (4, 2.7764), (9, 2.2622), (30, 2.0423)])
def test_t_quantile_against_the_printed_table(dof, value):
    assert logic.t_quantile(0.975, dof) == pytest.approx(value, abs=2e-3)


def test_t_interval():
    mean, half = logic.t_interval([1.0, 2.0, 3.0])
    assert mean == 2.0
    assert half == pytest.approx(4.3027 / math.sqrt(3), abs=2e-3)
    assert math.isnan(logic.t_interval([1.0])[1])
