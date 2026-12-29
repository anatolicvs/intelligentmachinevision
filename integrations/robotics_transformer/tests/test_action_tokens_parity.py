"""Parity of our NumPy RT-1 tokenizer (vla/vla_lab/rt_action_tokens.py) with the upstream RT-1 code (ours).

Part 1 needs only NumPy: the golden values of the upstream tests, the released action spec, the mode token, the float32
arithmetic of our port.
Part 2 needs the RT-1 environment of install_env.sh. The same actions go through the upstream RT1ActionTokenizer
(third_party/robotics_transformer/tokenizers/action_tokenizer.py) and through our port. The tokens and the decoded
actions must be equal bit for bit: in eager TensorFlow (mode="eager") and inside tf.function (mode="graph").
Limit of mode="graph": bounds with 8 or more entries. test_graph_mode_limit_is_the_tf_reciprocal shows the cause.

Run from the repository root:
  pixi run --frozen python -m pytest -q -p no:cacheprovider integrations/robotics_transformer/tests
  "$RT1_HOME/venv/bin/python" -m pytest -q -p no:cacheprovider integrations/robotics_transformer/tests
The first command runs part 1 and skips part 2. The second command runs both parts.
"""

from __future__ import annotations

import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

sys.dont_write_bytecode = True  # no __pycache__ inside the upstream submodule
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "vla"))
from vla_lab import rt_action_tokens as rt  # noqa: E402

SUBMODULE = REPO / "third_party" / "robotics_transformer"
SPEC_FILE = SUBMODULE / "trained_checkpoints" / "rt1main" / "policy_specs.pbtxt"
F32 = np.float32


def edge_neighbors(low: float, high: float) -> np.ndarray:
    """[256, 17] float32 values: each bin edge and 8 float32 steps on each side of it.

    The tokenizer first computes a - low. Near the middle of a symmetric range, |a| is small and its float32 steps
    vanish in a - low. So the step is the larger one of the steps of the edge and of (edge - low).
    """
    lo, hi = F32(low), F32(high)
    edges = (lo + np.arange(256, dtype=F32) / F32(255) * (hi - lo)).astype(F32)
    step = np.maximum(np.abs(np.spacing(edges)), np.abs(np.spacing((edges - lo).astype(F32))))
    return np.stack([edges + F32(k) * step for k in range(-8, 9)], axis=-1).astype(F32)


def edge_heavy_values(low: float, high: float, n: int, seed: int) -> np.ndarray:
    """float32 values: half within 8 float32 steps of a bin edge, half uniform, some outside [low, high]."""
    rng = np.random.default_rng(seed)
    near = edge_neighbors(low, high).ravel()
    width = float(F32(high) - F32(low))
    uniform = rng.uniform(low - 0.05 * width, high + 0.05 * width, size=n).astype(F32)
    return np.concatenate([np.resize(near, n // 2), uniform[: n - n // 2]]).astype(F32)


def random_rt1_actions(n: int, seed: int) -> dict:
    """n RT-1 actions for every key of the released spec, with edge-heavy float values."""
    rng = np.random.default_rng(seed)
    action = {}
    for k, name in enumerate(rt.RT1_ACTION_ORDER):
        size, low, high = rt.RT1_ACTION_SPEC[name]
        if low is None:
            action[name] = np.eye(size, dtype=np.int32)[rng.integers(0, size, n)]
        else:
            cols = [edge_heavy_values(low, high, n, seed + 31 * k + j) for j in range(size)]
            action[name] = np.stack([rng.permutation(c) for c in cols], axis=-1)
    return action


# ---------------------------------------------------------------- part 1: NumPy only


@pytest.mark.parametrize("mode", rt.MODES)
def test_upstream_golden_float_tokens(mode):
    """action_tokenizer_test.py:59-67 (vocab 10) and :87-105 (the bounds go to 0 and vocab - 1)."""
    assert rt.tokenize([0.1, 0.5, -0.8], -1.0, 1.0, vocab=10, mode=mode).tolist() == [4, 6, 0]
    assert rt.tokenize([-1.0, 1.0], -1.0, 1.0, vocab=10, mode=mode).tolist() == [0, 9]


def test_upstream_golden_onehot_tokens():
    """action_tokenizer_test.py:24-57: one-hot -> argmax, 0 -> [1, 0], 1 -> [0, 1], 3 (out of range) -> [1, 0]."""
    assert rt.onehot_tokenize([0, 1]).tolist() == [1]
    assert rt.onehot_detokenize(0, 2).tolist() == [1, 0]
    assert rt.onehot_detokenize(1, 2).tolist() == [0, 1]
    assert rt.onehot_detokenize(3, 2).tolist() == [1, 0]
    with pytest.raises(ValueError):
        rt.onehot_tokenize([1, 8])  # :34-42, "not one hot"


@pytest.mark.parametrize("mode", rt.MODES)
def test_upstream_round_trip_two_decimals(mode):
    """action_tokenizer_test.py:114-187: vocab 1024, the round trip agrees to 2 decimal places."""
    rng = np.random.default_rng(0)
    for low, high, lo_draw, hi_draw in ((-1.0, 1.0, -1.0, 1.0), (-np.pi / 2, np.pi / 2, -np.pi / 2, np.pi / 2), (-1.0, 1.0, 0.0, 1.0)):
        a = rng.uniform(lo_draw, hi_draw, size=(1000, 3)).astype(F32)
        back = rt.detokenize(rt.tokenize(a, low, high, vocab=1024, mode=mode), low, high, vocab=1024, mode=mode)
        assert np.all(np.round(np.abs(back - a), 2) == 0)


def test_tokenize_computes_in_float32():
    """Float32 like the RT-1 code: 0.82745093 -> 233. The float64 formula gives 232."""
    x = F32(0.82745093)
    assert int(rt.tokenize(x, -1.0, 1.0)) == 233
    assert int(((float(x) + 1.0) / 2.0) * 255) == 232


@pytest.mark.parametrize("low, high", [(-1.0, 1.0), (-1.5707964, 1.5707964), (-3.1415927, 3.1415927)])
def test_edge_values_reach_every_bin_edge(low, high):
    """The test values cover all 256 bin edges of the released ranges, also next to zero motion (token 127).

    Inner edges 1 to 254: 17 distinct values of a - low. Edges 1 to 255: the eager token changes across the 17 values.
    """
    lo, hi = F32(low), F32(high)
    near = np.clip(edge_neighbors(low, high), lo, hi)
    distinct = np.array([len(np.unique(row)) for row in (near - lo).astype(F32)])
    assert np.all(distinct[1:255] == 17)
    tokens = rt.tokenize(near, low, high, mode="eager")
    assert all(len(np.unique(row)) == 2 for row in tokens[1:])


def test_bounds_from_data_keeps_a_float32_range():
    """A constant dimension gets a range that float32 keeps: token 0, no division by zero, no RuntimeWarning.

    Before the fix, a constant 40, 100 or 180 gave high == low in float32 and the token -2147483648.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for value in (0.0, 3.041, 20.0, 40.0, 100.0, 180.0, -100.0, 1e6):
            actions = np.full((4, 1), value)
            low, high = rt.bounds_from_data(actions)
            assert F32(high[0]) > F32(low[0])
            assert rt.tokenize(actions, low, high).ravel().tolist() == [0] * 4
    with pytest.raises(ValueError):
        rt.tokenize([100.0], 100.0, 100.0)


def parse_bounded_specs(text: str) -> dict:
    """name -> (size, dtype, minimum, maximum) for each bounded_tensor_spec_value in a tf_agents pbtxt spec file."""
    pattern = re.compile(
        r'bounded_tensor_spec_value \{\s*name: "(\w+)"\s*shape \{\s*dim \{\s*size: (\d+)\s*\}\s*\}\s*dtype: (DT_\w+)'
        r"\s*minimum \{.*?(?:float_val|int_val): (-?[\d.]+)\s*\}\s*maximum \{.*?(?:float_val|int_val): (-?[\d.]+)\s*\}",
        re.S)
    specs = {}
    for name, size, dtype, low, high in pattern.findall(text):
        value = (int(size), dtype, F32(low), F32(high))
        assert specs.setdefault(name, value) == value, f"two different specs for {name}"
    return specs


@pytest.mark.skipif(not SPEC_FILE.is_file(), reason="needs the submodule third_party/robotics_transformer")
def test_our_spec_equals_the_released_spec():
    """policy_specs.pbtxt:233-395: same names, sizes and float32 bounds as rt.RT1_ACTION_SPEC."""
    specs = parse_bounded_specs(SPEC_FILE.read_text())
    action_keys = {k: specs[k] for k in rt.RT1_ACTION_SPEC}
    for name, (size, low, high) in rt.RT1_ACTION_SPEC.items():
        got_size, dtype, got_low, got_high = action_keys[name]
        assert got_size == size
        if low is None:
            assert dtype == "DT_INT32" and (got_low, got_high) == (0, 1)
        else:
            assert dtype == "DT_FLOAT" and (got_low, got_high) == (F32(low), F32(high))
    assert sum(1 if rt.RT1_ACTION_SPEC[n][1] is None else rt.RT1_ACTION_SPEC[n][0] for n in rt.RT1_ACTION_ORDER) == 11
    for folder in ("rt1multirobot", "rt1simreal"):  # the three folders ship the same spec file
        assert (SPEC_FILE.parents[1] / folder / "policy_specs.pbtxt").read_text() == SPEC_FILE.read_text()


def test_rt1_layout_and_mode_token():
    """11 tokens in RT1_ACTION_ORDER. Mode tokens 0, 1, 2 decode to one-hot; any token >= 3 decodes to class 0."""
    action = {name: np.zeros(size, F32) for name, (size, low, _) in rt.RT1_ACTION_SPEC.items() if low is not None}
    action["terminate_episode"] = np.array([0, 1, 0], np.int32)  # mode 1: arm + gripper
    action["world_vector"] = np.array([-1.0, 0.0, 1.0], F32)
    tokens = rt.rt1_tokenize(action)
    assert tokens.shape == (11,) and tokens.dtype == np.int32
    assert tokens[0] == rt.RT1_MODE_ARM and tokens[1:4].tolist() == [0, 127, 255]
    back = rt.rt1_detokenize(tokens)
    assert back["terminate_episode"].tolist() == [0, 1, 0]
    assert back["world_vector"][1] == F32(127) / F32(255) * F32(2) - F32(1)  # zero motion decodes to -0.0039215
    for token in range(256):
        tokens[0] = token
        expected = [1, 0, 0] if token >= 3 else np.eye(3, dtype=np.int32)[token].tolist()
        assert rt.rt1_detokenize(tokens)["terminate_episode"].tolist() == expected


def test_modes_differ_only_near_bin_edges():
    """Eager and graph arithmetic: at most 1 token apart, only next to a bin edge. Decoded values differ by at most
    one float32 step of the range width (2.4e-7 for the ranges +-1 and +-pi/2)."""
    a = edge_heavy_values(-np.pi / 2, np.pi / 2, 100_000, seed=3)
    eager = rt.tokenize(a, -1.5707964, 1.5707964, mode="eager")
    graph = rt.tokenize(a, -1.5707964, 1.5707964, mode="graph")
    diff = graph.astype(np.int64) - eager
    assert set(np.unique(diff).tolist()) <= {-1, 0, 1} and np.any(diff != 0)
    scaled = (np.clip(a, F32(-1.5707964), F32(1.5707964)) - F32(-1.5707964)) / (F32(1.5707964) * 2) * 255.0
    assert np.all(np.abs(scaled[diff != 0] - np.round(scaled[diff != 0])) < 1e-4)
    t = np.arange(256)
    for low, high in ((-1.0, 1.0), (-1.5707964, 1.5707964), (-3.1415927, 3.1415927)):
        d_eager = rt.detokenize(t, low, high, mode="eager")
        d_graph = rt.detokenize(t, low, high, mode="graph")
        assert np.any(d_eager != d_graph)
        assert np.all(np.abs(d_eager - d_graph) <= np.spacing(F32(high) - F32(low)))


def test_bad_mode_and_bad_shapes_raise():
    with pytest.raises(ValueError):
        rt.tokenize([0.0], -1.0, 1.0, mode="round")
    with pytest.raises(ValueError):
        rt.rt1_detokenize(np.zeros(8, np.int32))
    action = {n: np.zeros(s, F32) for n, (s, _, _) in rt.RT1_ACTION_SPEC.items()}
    action["terminate_episode"] = np.array([0, 1, 0], np.int32)
    rt.rt1_tokenize(action)  # valid
    with pytest.raises(ValueError):
        rt.rt1_tokenize({**action, "world_vector": np.zeros(2, F32)})


# ---------------------------------------------------------------- part 2: the upstream code in TensorFlow


@pytest.fixture(scope="module")
def upstream():
    """The upstream tokenizer for the rt1main action spec, in the released token order."""
    tf = pytest.importorskip("tensorflow", reason="needs the RT-1 environment of install_env.sh")
    pytest.importorskip("tf_agents", reason="needs the RT-1 environment of install_env.sh")
    pytest.importorskip("tensor2robot", reason="needs tensor2robot from install_env.sh")
    from robotics_transformer.tokenizers import action_tokenizer
    from tensor2robot.utils import tensorspec_utils
    from tf_agents.specs import tensor_spec

    spec = tensor_spec.from_pbtxt_file(str(SPEC_FILE))["collect_data_spec"].action
    struct = tensorspec_utils.TensorSpecStruct()
    for name in rt.RT1_ACTION_ORDER:
        struct[name] = spec[name]
    tokenizer = action_tokenizer.RT1ActionTokenizer(struct, vocab_size=rt.VOCAB, action_order=list(rt.RT1_ACTION_ORDER))
    assert tokenizer.tokens_per_action == rt.RT1_TOKENS_PER_STEP
    return {"tf": tf, "tokenizer": tokenizer, "spec": spec, "struct": tensorspec_utils.TensorSpecStruct,
            "module": action_tokenizer, "tensor_spec": tensor_spec}


def run_upstream(up, fn_name: str, arg, mode: str):
    fn = getattr(up["tokenizer"], fn_name)
    return (up["tf"].function(fn) if mode == "graph" else fn)(arg)


@pytest.mark.parametrize("mode", rt.MODES)
def test_tokenize_parity_with_upstream(upstream, mode):
    """100,000 actions of the released spec, half of the float values next to a bin edge: equal tokens."""
    tf = upstream["tf"]
    action = random_rt1_actions(100_000, seed=11)
    tf_action = upstream["struct"](**{k: tf.constant(v) for k, v in action.items()})
    theirs = np.asarray(run_upstream(upstream, "tokenize", tf_action, mode))
    ours = rt.rt1_tokenize(action, mode=mode)
    assert theirs.shape == ours.shape == (100_000, 11)
    np.testing.assert_array_equal(ours, theirs)


def test_upstream_eager_and_graph_tokens_differ(upstream):
    """The parity test above is sensitive: the upstream code itself gives other tokens inside tf.function."""
    tf = upstream["tf"]
    action = random_rt1_actions(100_000, seed=11)
    tf_action = upstream["struct"](**{k: tf.constant(v) for k, v in action.items()})
    eager = np.asarray(run_upstream(upstream, "tokenize", tf_action, "eager"))
    graph = np.asarray(run_upstream(upstream, "tokenize", tf_action, "graph"))
    changed = eager != graph
    assert changed.any() and set(np.unique(graph[changed] - eager[changed]).tolist()) <= {-1, 1}


@pytest.mark.parametrize("mode", rt.MODES)
def test_detokenize_parity_with_upstream(upstream, mode):
    """All 256 tokens at each of the 11 positions: equal actions, bit for bit (float32), equal one-hot modes."""
    tf = upstream["tf"]
    grid = np.tile(np.arange(256, dtype=np.int32)[:, None], (1, 11))
    theirs = run_upstream(upstream, "detokenize", tf.constant(grid), mode)
    ours = rt.rt1_detokenize(grid, mode=mode)
    for name in rt.RT1_ACTION_ORDER:
        t, o = np.asarray(theirs[name]), ours[name]
        assert t.dtype == o.dtype and t.shape == o.shape
        np.testing.assert_array_equal(o.view(np.int32), t.view(np.int32), err_msg=name)


def per_dimension_tokenizer(up, dims: int, seed: int = 5):
    """An upstream tokenizer for one action key with its own bounds for each of dims dimensions."""
    tf, tensor_spec = up["tf"], up["tensor_spec"]
    rng = np.random.default_rng(seed)
    low = rng.uniform(-3, 0, dims).astype(F32)
    high = (low + rng.uniform(0.01, 5, dims)).astype(F32)
    spec = up["struct"]()
    spec.action = tensor_spec.BoundedTensorSpec((dims,), dtype=tf.float32, minimum=low, maximum=high, name="action")
    tokenizer = up["module"].RT1ActionTokenizer(spec, vocab_size=256)
    a = np.stack([edge_heavy_values(lo, hi, 20_000, seed=i) for i, (lo, hi) in enumerate(zip(low, high))], -1)
    return tokenizer, low, high, a


@pytest.mark.parametrize("mode, dims", [("eager", 1), ("eager", 7), ("eager", 8), ("eager", 16), ("eager", 100),
                                        ("graph", 1), ("graph", 2), ("graph", 7)])
def test_tokenize_parity_per_dimension_bounds(upstream, mode, dims):
    """Bounds that differ for each dimension, like dataset percentiles: equal tokens.

    Eager mode: any number of dimensions. Graph mode: up to 7 dimensions. From 8 dimensions on, the tf.function tokens
    depend on the CPU (next test), so our port cannot give them.
    """
    tf = upstream["tf"]
    tokenizer, low, high, a = per_dimension_tokenizer(upstream, dims)
    fn = tf.function(tokenizer.tokenize) if mode == "graph" else tokenizer.tokenize
    theirs = np.asarray(fn(upstream["struct"](action=tf.constant(a))))
    np.testing.assert_array_equal(rt.tokenize(a, low, high, mode=mode), theirs)


def test_graph_mode_limit_is_the_tf_reciprocal(upstream):
    """The cause of the limit of mode="graph", on x86_64 CPUs.

    Inside tf.function, (a - low) / (high - low) * 255 becomes (a - low) * (Reciprocal(high - low) * 255).
    TensorFlow 2.11.1 computes Reciprocal exactly for up to 7 float32 entries. For 8 or more entries its CPU kernel
    is not exact, and the result depends on the CPU. Our mode="graph" computes 1 / c exactly. With the reciprocal of
    TensorFlow in the folded constant, the formula gives the tf.function tokens bit for bit for 8, 16 and 100 dimensions.
    """
    tf = upstream["tf"]
    c = np.random.default_rng(7).uniform(0.01, 5, 7 * 200).astype(F32)
    for n in range(1, 8):
        rows = c[: n * 200].reshape(200, n)
        theirs = np.stack([tf.math.reciprocal(tf.constant(row)).numpy() for row in rows])
        np.testing.assert_array_equal(theirs, F32(1) / rows, err_msg=f"{n} entries")
    for dims in (8, 16, 100):
        tokenizer, low, high, a = per_dimension_tokenizer(upstream, dims)
        theirs = np.asarray(tf.function(tokenizer.tokenize)(upstream["struct"](action=tf.constant(a))))
        k_tf = (tf.math.reciprocal(tf.constant(high - low)).numpy() * F32(255)).astype(F32)
        with_tf_reciprocal = ((np.clip(a, low, high) - low) * k_tf).astype(np.int32)
        np.testing.assert_array_equal(with_tf_reciprocal, theirs, err_msg=f"{dims} dimensions")


def test_upstream_detokenize_needs_scalar_bounds(upstream):
    """Documented difference: with one bound per dimension, the upstream detokenize returns size x size values.

    action_tokenizer.py:148-156 slices one token, [..., 1], and multiplies it by the bound array, [size].
    Our detokenize returns size values. The released specs have scalar bounds, so the checkpoints are not affected.
    """
    tf, tensor_spec = upstream["tf"], upstream["tensor_spec"]
    low, high = np.array([-1, -2, -3], F32), np.array([1, 2, 3], F32)
    spec = upstream["struct"]()
    spec.world_vector = tensor_spec.BoundedTensorSpec((3,), dtype=tf.float32, minimum=low, maximum=high, name="world_vector")
    tokenizer = upstream["module"].RT1ActionTokenizer(spec, vocab_size=256)
    tokens = np.array([[191, 159, 148]], np.int32)
    assert tuple(tokenizer.detokenize(tf.constant(tokens))["world_vector"].shape) == (1, 9)
    assert rt.detokenize(tokens, low, high).shape == (1, 3)
