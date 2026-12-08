"""Tests of integrations/cosmos3/libero_policy_server.py (ours).

The first test needs no framework. The second one imports cosmos-framework and is skipped without it.
Run from the repository root with the Python of the cosmos environment:
    $COSMOS_PY -m pytest -q -p no:cacheprovider integrations/cosmos3/tests/test_libero_policy_server.py
"""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import libero_policy_server as launcher  # noqa: E402


class _Overrides:
    def __init__(self) -> None:
        self.guardrails = True
        self.checkpoint_path = "some/checkpoint"


class _Args:
    def build_setup_overrides(self) -> _Overrides:
        return _Overrides()


def test_patch_sets_guardrails_false_and_keeps_the_other_values():
    module = types.SimpleNamespace(ActionServerArgs=type("ActionServerArgs", (_Args,), {}))
    assert module.ActionServerArgs().build_setup_overrides().guardrails is True
    launcher.patch_guardrails_off(module)
    overrides = module.ActionServerArgs().build_setup_overrides()
    assert overrides.guardrails is False
    assert overrides.checkpoint_path == "some/checkpoint"
    patched = module.ActionServerArgs.build_setup_overrides
    launcher.patch_guardrails_off(module)                       # a second call changes nothing
    assert module.ActionServerArgs.build_setup_overrides is patched


def test_patch_on_the_real_upstream_server_class(monkeypatch):
    """The upstream class still has the method that we patch, and its result has the field ``guardrails``."""
    pytest.importorskip("cosmos_framework")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")              # the module imports the attention code; no GPU necessary
    try:
        from cosmos_framework.scripts import action_policy_server_libero as upstream
    except Exception as error:                                  # for example a V100 node: cuDNN refuses the GPU
        pytest.skip(f"upstream server module does not import here: {type(error).__name__}")
    args = upstream.ActionServerArgs.model_validate({"checkpoint": {"checkpoint_path": "some/checkpoint"}})
    before = args.build_setup_overrides()
    assert before.guardrails is True
    launcher.patch_guardrails_off(upstream)
    after = upstream.ActionServerArgs.model_validate({"checkpoint": {"checkpoint_path": "some/checkpoint"}}).build_setup_overrides()
    assert after.guardrails is False
    assert after.checkpoint_path == before.checkpoint_path and after.sampler == before.sampler
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
