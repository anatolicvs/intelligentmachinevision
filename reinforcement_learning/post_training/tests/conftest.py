"""Shared fixtures: the import paths, and a tiny random Qwen3.5 text model that runs on a CPU in milliseconds."""

import pathlib
import sys

import pytest
import torch

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import pins  # noqa: E402

sys.path.insert(0, str(pins.COOKBOOK))


def tiny_model(seed: int = 0, vocab: int = 61):
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    torch.manual_seed(seed)
    config = Qwen3_5TextConfig(vocab_size=vocab, hidden_size=32, intermediate_size=48, num_hidden_layers=4,
                               num_attention_heads=2, num_key_value_heads=1, head_dim=16, linear_num_key_heads=2,
                               linear_num_value_heads=2, linear_key_head_dim=8, linear_value_head_dim=8,
                               max_position_embeddings=256, tie_word_embeddings=False, eos_token_id=1, pad_token_id=0)
    return Qwen3_5ForCausalLM(config).float().eval()


@pytest.fixture()
def resources(tmp_path):
    from local_session import LocalResources

    res = LocalResources("tiny", with_generator=True, generator="torch", device="cpu", checkpoint_dir=tmp_path,
                         model=tiny_model(), stop_ids=(1,), max_batch_tokens=64)
    yield res
    res.stop()
