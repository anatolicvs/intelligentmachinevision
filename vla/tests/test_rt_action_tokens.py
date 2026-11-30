"""Tests of vla/vla_lab/rt_action_tokens.py: the rules of the RT-1 tokenizer code and of the RT-2 paper.

These tests need only NumPy. The bit-for-bit comparison with the upstream RT-1 code in TensorFlow is in
integrations/robotics_transformer/tests/test_action_tokens_parity.py.
Run: pixi run --frozen python -m pytest -q -p no:cacheprovider vla/tests/test_rt_action_tokens.py
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vla_lab import rt_action_tokens as rt  # noqa: E402

LOW, HIGH = np.full(7, -1.0), np.full(7, 1.0)


def test_bounds_map_to_first_and_last_bin():
    assert rt.tokenize(LOW, LOW, HIGH).tolist() == [0] * 7
    assert rt.tokenize(HIGH, LOW, HIGH).tolist() == [255] * 7


def test_out_of_range_actions_are_clipped():
    """action_tokenizer.py:119: tf.clip_by_value before bucketing."""
    assert rt.tokenize(np.full(7, 5.0), LOW, HIGH).tolist() == [255] * 7


def test_floor_quantization_error_is_at_most_one_bin():
    """tf.cast truncates: the round trip loses up to (high - low) / 255.

    The float32 arithmetic adds up to one float32 step of (high - low), 2.4e-7 here. These 1.4 million values exceed
    the exact bin width by up to 9.6e-9, so a tolerance of 1e-12 would fail.
    """
    a = np.random.default_rng(0).uniform(-1, 1, size=(200_000, 7))
    err = np.abs(rt.detokenize(rt.tokenize(a, LOW, HIGH), LOW, HIGH) - a)
    float32_step = float(np.spacing(np.float32(HIGH[0] - LOW[0])))
    assert np.all(err <= rt.max_round_trip_error(LOW, HIGH) + float32_step)
    assert err.max() > 0.5 * rt.max_round_trip_error(LOW, HIGH)[0]  # floor, not round


def test_rt2_text_round_trip():
    """RT-2 p. 5-6: 8 integers, terminate first."""
    tokens = rt.tokenize(np.array([0.1, -0.2, 0.3, 0.0, 0.5, -0.5, 1.0]), LOW, HIGH)
    text = rt.to_text(0, tokens)
    assert len(text.split()) == 8
    term, back = rt.from_text(text)
    assert term == 0 and np.array_equal(back, tokens)


@pytest.mark.parametrize("bad", ["1 2 3", "0 1 2 3 4 5 6 256", "2 1 1 1 1 1 1 1", "pick up the can"])
def test_invalid_strings_are_rejected(bad):
    """RT-2 restricts decoding to valid action tokens on robot prompts (Sec. 3.2)."""
    with pytest.raises(ValueError):
        rt.from_text(bad)
