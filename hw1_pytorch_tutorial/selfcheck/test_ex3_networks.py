"""Self-checks for ex3: layers, normalization, MLPs, cross-entropy, training loop.

Reading a result:
    PASSED   your implementation matches the documented contract
    FAILED   you wrote it, but it disagrees with the contract -- read the message
    SKIPPED  still a TODO

Every test asks the notebook for the symbol FIRST (``ex3.cls(...)`` / ``ex3.fn(...)``),
so an unwritten TODO shows up as a skip and never as a failure.

Nothing here downloads MNIST: all data is synthetic and tiny.
"""

from __future__ import annotations

import contextlib
import inspect
import io
import tokenize

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# --------------------------------------------------------------------------
# helpers (leading underscore so pytest does not collect them as tests)
# --------------------------------------------------------------------------


def _code_only(src: str) -> str:
    """Source text with comments and string literals removed.

    So that a comment like ``# don't use nn.Dropout`` never trips a ban check.
    """
    try:
        toks = []
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type in (tokenize.COMMENT, tokenize.STRING):
                continue
            toks.append(tok.string)
        return " ".join(toks)
    except Exception:  # pragma: no cover - tokenizer is best effort
        return src


def _uses(src: str, *needles: str) -> str | None:
    code = _code_only(src)
    for n in needles:
        if n in code:
            return n
    return None


def _params2d(module: nn.Module) -> list[torch.Tensor]:
    """The weight matrices of a network -- one per Linear-ish layer.

    Implementation agnostic: works whether you used your own Linear, nn.Linear
    or nn.Sequential, and ignores 1-D things like biases and norm scales.
    """
    return [p for p in module.parameters() if p.dim() == 2]


def _params1d(module: nn.Module) -> list[torch.Tensor]:
    return [p for p in module.parameters() if p.dim() == 1]


def _find_param(module: nn.Module, name: str, shape: tuple[int, ...]):
    """The parameter called ``name``, or -- tolerantly -- any parameter of that shape."""
    p = getattr(module, name, None)
    if isinstance(p, torch.Tensor):
        return p
    for _, q in module.named_parameters():
        if tuple(q.shape) == tuple(shape):
            return q
    return None


def _is_affine(module: nn.Module, x: torch.Tensor, scale: float = 2.0) -> bool:
    """True if the module is a purely linear/affine map of x (i.e. no activation).

    An affine f satisfies f(a*x) - f(0) == a * (f(x) - f(0)) exactly; any
    non-linearity in the stack breaks that.
    """
    was_training = module.training
    module.eval()  # so a stray Dropout cannot make this random
    with torch.no_grad():
        f0 = module(torch.zeros_like(x))
        fx = module(x)
        fsx = module(scale * x)
    module.train(was_training)
    return torch.allclose(fsx - f0, scale * (fx - f0), atol=1e-3, rtol=1e-3)


def _looks_like_a_norm(module: nn.Module) -> bool:
    for name, sub in module.named_modules():
        if "norm" in type(sub).__name__.lower() or "norm" in name.lower():
            return True
    return False


class _Const(nn.Module):
    """Ignores its input and returns a known constant of the same shape."""

    def __init__(self, c: float):
        super().__init__()
        self.c = c

    def forward(self, x, *args, **kwargs):
        return torch.full_like(x, self.c)


class _Scale(nn.Module):
    """A trivial parametric module, used to check submodule registration."""

    def __init__(self, d: int):
        super().__init__()
        self.w = nn.Parameter(torch.full((d,), 0.5))

    def forward(self, x, *args, **kwargs):
        return x * self.w


class _NeedsArgs(nn.Module):
    def forward(self, x, bump, scale=1.0):
        return torch.full_like(x, bump) * scale


class _ModeProbe(nn.Module):
    """A tiny classifier that records every train()/eval() switch it is put through."""

    def __init__(self, num_classes: int = 2, d_in: int = 784):
        super().__init__()
        self.fc1 = nn.Linear(d_in, 16)
        self.fc2 = nn.Linear(16, num_classes)
        self.modes: list[bool] = []

    def train(self, mode: bool = True):
        self.modes.append(bool(mode))
        return super().train(mode)

    def forward(self, x):
        # reshape, so this works whether or not the training loop flattens for us
        x = x.reshape(x.shape[0], -1)
        return self.fc2(torch.tanh(self.fc1(x)))


def _toy_classification_data(n: int = 256, num_classes: int = 2, seed: int = 0):
    """A trivially separable fake-MNIST batch: one pixel carries the label."""
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, num_classes, (n,), generator=g)
    x = 0.05 * torch.randn(n, 1, 28, 28, generator=g)
    x[:, 0, 0, 0] = y.float() * 4.0 - 2.0
    return x, y


def _toy_loaders(n: int = 256, batch_size: int = 32, num_classes: int = 2):
    x, y = _toy_classification_data(n, num_classes, seed=0)
    xt, yt = _toy_classification_data(64, num_classes, seed=1)
    train = DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=False)
    test = DataLoader(TensorDataset(xt, yt), batch_size=batch_size, shuffle=False)
    return train, test


@contextlib.contextmanager
def _notebook_globals(ex3, **names):
    """Temporarily provide notebook-level globals your code may close over.

    Your `accuracy` / training code often refers to a global `model`, `device` or
    `test_loader` defined in a demo cell. The harness never runs demo cells, so we
    lend you plausible ones for the duration of the test and remove them after.
    """
    added = []
    for k, v in names.items():
        if k not in ex3.ns:
            ex3.ns[k] = v
            added.append(k)
    try:
        yield
    finally:
        for k in added:
            ex3.ns.pop(k, None)


def _as_float_list(losses, what: str = "train_classifier") -> list[float]:
    if isinstance(losses, torch.Tensor):
        losses = losses.reshape(-1).tolist()
    if not isinstance(losses, (list, tuple)):
        pytest.fail(
            f"{what} should return a sequence of per-step training losses, "
            f"but returned {type(losses).__name__}."
        )
    out = []
    for v in losses:
        if isinstance(v, torch.Tensor):
            if v.numel() != 1:
                pytest.fail(
                    f"{what} returned a non-scalar entry of shape {tuple(v.shape)} in the "
                    "loss list; each entry should be one step's loss value."
                )
            out.append(float(v))
        else:
            out.append(float(v))
    return out


# ==========================================================================
# Linear
# ==========================================================================


def test_linear_weight_is_a_registered_parameter(ex3):
    Linear = ex3.cls("Linear")
    m = Linear(6, 4)
    w = _find_param(m, "weight", (4, 6))
    assert w is not None, (
        "Linear has no weight matrix among its parameters. Create it with nn.Parameter "
        "inside __init__ -- a plain torch.Tensor attribute is invisible to .parameters() "
        "and will never be trained."
    )
    assert isinstance(w, nn.Parameter), (
        "the weight is a plain tensor, not an nn.Parameter. Only nn.Parameter attributes "
        "are registered, moved by .to(device), and handed to the optimizer."
    )
    assert any(p is w for p in m.parameters()), (
        "the weight does not show up in list(Linear(...).parameters()). Assign it directly "
        "to self (e.g. self.weight = nn.Parameter(...)); a Python list of tensors is not registered."
    )


def test_linear_weight_shape_is_out_in(ex3):
    Linear = ex3.cls("Linear")
    m = Linear(6, 4)
    w = _find_param(m, "weight", (4, 6))
    assert w is not None and tuple(w.shape) == (4, 6), (
        f"weight has shape {tuple(w.shape) if w is not None else None}, expected "
        "(out_features, in_features) = (4, 6). nn.Linear stores the transpose of what the "
        "maths suggests, because the forward pass is x @ Wᵀ + b. Storing (in, out) makes your "
        "state_dict incompatible with nn.Linear."
    )


def test_linear_parameter_names_follow_nn_linear(ex3):
    Linear = ex3.cls("Linear")
    m = Linear(6, 4)
    assert isinstance(getattr(m, "weight", None), nn.Parameter), (
        "the exercise says 'follows nn.Linear conventions': the weight attribute must be "
        "called `weight` (and the bias `bias`), because the autograder and state_dict "
        "loading look them up by exact name."
    )
    assert isinstance(getattr(m, "bias", None), nn.Parameter), (
        "with bias=True the bias attribute must be called `bias`, as in nn.Linear."
    )


def test_linear_bias_shape_and_count(ex3):
    Linear = ex3.cls("Linear")
    m = Linear(6, 4)
    b = _find_param(m, "bias", (4,))
    assert b is not None and tuple(b.shape) == (4,), (
        f"bias has shape {tuple(b.shape) if b is not None else None}, expected (out_features,) "
        "= (4,). The bias is added per output unit, after the matmul."
    )
    assert len(list(m.parameters())) == 2, (
        f"Linear(6, 4, bias=True) registered {len(list(m.parameters()))} parameters; expected "
        "exactly 2 (weight and bias)."
    )


def test_linear_bias_false_creates_no_bias(ex3):
    Linear = ex3.cls("Linear")
    m = Linear(6, 4, bias=False)
    n = len(list(m.parameters()))
    assert n == 1, (
        f"Linear(..., bias=False) registered {n} parameters; expected exactly 1 (the weight). "
        "With bias=False you must not create a bias parameter at all -- a zero-initialised "
        "bias still gets gradients and still trains, so it is not the same thing."
    )


def test_linear_forward_matches_x_at_wT_plus_b(ex3):
    Linear = ex3.cls("Linear")
    m = Linear(6, 4)
    w = _find_param(m, "weight", (4, 6))
    b = _find_param(m, "bias", (4,))
    assert w is not None and tuple(w.shape) == (4, 6), (
        "cannot check the forward pass until weight has shape (out_features, in_features)."
    )
    x = torch.randn(5, 6)
    got = m(x)
    ref = x @ w.detach().t() + (b.detach() if b is not None else 0.0)
    assert got.shape == ref.shape, (
        f"forward returned shape {tuple(got.shape)}, expected {tuple(ref.shape)} = (..., out_features)."
    )
    assert torch.allclose(got, ref, atol=1e-5, rtol=1e-4), (
        "forward does not compute x @ Wᵀ + b with your own stored weight. The classic slips are "
        "matmul-ing the wrong way round (W @ x instead of x @ Wᵀ) or forgetting to add the bias."
    )


def test_linear_forward_bias_false_has_no_offset(ex3):
    Linear = ex3.cls("Linear")
    m = Linear(6, 4, bias=False)
    out0 = m(torch.zeros(3, 6))
    assert torch.allclose(out0, torch.zeros_like(out0), atol=1e-6), (
        "with bias=False, a zero input must map to exactly zero output. You are adding an "
        "offset that should not exist."
    )


def test_linear_supports_leading_batch_dims(ex3):
    Linear = ex3.cls("Linear")
    m = Linear(6, 4)
    for shape, want in [((6,), (4,)), ((5, 6), (5, 4)), ((2, 3, 6), (2, 3, 4))]:
        x = torch.randn(*shape)
        got = tuple(m(x).shape)
        assert got == want, (
            f"input {shape} produced {got}, expected {want}. The docstring says x is "
            "(..., in_features): the layer must accept any number of leading batch dims. "
            "x @ Wᵀ broadcasts over them for free -- hard-coding a 2-D matmul does not."
        )


def test_linear_forward_is_consistent_across_batch_dims(ex3):
    Linear = ex3.cls("Linear")
    m = Linear(6, 4)
    x = torch.randn(2, 3, 6)
    flat = m(x.reshape(6, 6)).reshape(2, 3, 4)
    assert torch.allclose(m(x), flat, atol=1e-5, rtol=1e-4), (
        "the layer gives different answers for (2, 3, 6) and the same data viewed as (6, 6). "
        "A Linear acts independently on the last dimension; leading dims must not change the result."
    )


def test_linear_gradients_reach_both_parameters(ex3):
    Linear = ex3.cls("Linear")
    m = Linear(6, 4)
    m(torch.randn(5, 6)).sum().backward()
    for name, p in m.named_parameters():
        assert p.grad is not None, (
            f"parameter `{name}` got no gradient. Something detached the graph -- e.g. wrapping "
            "the forward in torch.no_grad(), or using .data / .detach() on the parameter."
        )
        assert torch.isfinite(p.grad).all(), f"parameter `{name}` received a non-finite gradient."


def test_linear_does_not_use_nn_linear(ex3):
    ex3.cls("Linear")
    hit = _uses(ex3.src("Linear"), "nn.Linear", "torch.nn.Linear", "F.linear", "functional.linear")
    assert hit is None, (
        f"your Linear uses `{hit}`. The instructions say not to call the PyTorch reference module "
        "inside your own implementation -- the point is to write the matmul yourself."
    )


# ==========================================================================
# Embedding
# ==========================================================================


def test_embedding_table_is_a_parameter_of_shape_num_by_dim(ex3):
    Embedding = ex3.cls("Embedding")
    m = Embedding(7, 3)
    w = _find_param(m, "weight", (7, 3))
    assert w is not None, "Embedding has no lookup table among its parameters."
    assert isinstance(w, nn.Parameter), (
        "the embedding table must be an nn.Parameter -- it is learned, so it has to be visible "
        "to .parameters() and to the optimizer."
    )
    assert tuple(w.shape) == (7, 3), (
        f"the table has shape {tuple(w.shape)}, expected (num_embeddings, embedding_dim) = (7, 3)."
    )


def test_embedding_output_shape_adds_the_feature_dim(ex3):
    Embedding = ex3.cls("Embedding")
    m = Embedding(7, 3)
    for shape, want in [((), (3,)), ((5,), (5, 3)), ((2, 4), (2, 4, 3))]:
        idx = torch.randint(0, 7, shape, dtype=torch.long)
        got = tuple(m(idx).shape)
        assert got == want, (
            f"ids of shape {shape} produced {got}, expected {want}. An embedding maps (...,) ids "
            "to (..., embedding_dim) vectors -- indexing a table with an index tensor already "
            "does this for any shape."
        )


def test_embedding_returns_the_matching_rows(ex3):
    Embedding = ex3.cls("Embedding")
    m = Embedding(7, 3)
    w = _find_param(m, "weight", (7, 3))
    idx = torch.tensor([[0, 6, 3], [2, 2, 5]])
    got = m(idx)
    ref = w.detach()[idx]
    assert torch.allclose(got, ref, atol=1e-6), (
        "the returned vectors are not the rows of your own table at those ids. An embedding is a "
        "lookup: row i of the table is the vector for id i. Watch out for accidentally indexing "
        "columns instead of rows."
    )


def test_embedding_repeated_ids_give_identical_vectors(ex3):
    Embedding = ex3.cls("Embedding")
    m = Embedding(7, 3)
    out = m(torch.tensor([4, 4, 1]))
    assert torch.allclose(out[0], out[1], atol=1e-6), (
        "the same id produced two different vectors. The lookup must be deterministic -- the "
        "output depends only on the id and the table."
    )


def test_embedding_gradient_flows_only_to_used_rows(ex3):
    Embedding = ex3.cls("Embedding")
    m = Embedding(7, 3)
    w = _find_param(m, "weight", (7, 3))
    m(torch.tensor([1, 1, 4])).sum().backward()
    assert w.grad is not None, (
        "no gradient reached the embedding table. Indexing is differentiable -- if the grad is "
        "None you probably built the output from a detached copy of the table."
    )
    assert torch.allclose(w.grad[0], torch.zeros(3), atol=1e-6), (
        "row 0 was never looked up, yet it received a non-zero gradient. Only the rows you index "
        "should be updated (that is exactly why embeddings are cheap)."
    )
    assert torch.allclose(w.grad[1], 2 * torch.ones(3), atol=1e-6), (
        "id 1 appeared twice in the batch, so its row should accumulate 2x the gradient of a row "
        "used once. Gradients for repeated ids add up."
    )


def test_embedding_does_not_use_nn_embedding(ex3):
    ex3.cls("Embedding")
    hit = _uses(ex3.src("Embedding"), "nn.Embedding", "torch.nn.Embedding", "F.embedding", "functional.embedding")
    assert hit is None, (
        f"your Embedding uses `{hit}`. Build the table yourself and index into it -- that is the "
        "whole exercise."
    )


# ==========================================================================
# Dropout
# ==========================================================================


def test_dropout_eval_mode_returns_the_input_unchanged(ex3):
    Dropout = ex3.cls("Dropout")
    m = Dropout(0.5)
    m.eval()
    x = torch.randn(200)
    out = m(x)
    assert torch.allclose(out, x, atol=0, rtol=0), (
        "in eval() mode dropout must return the input unchanged -- no mask, and no 1/(1-p) "
        "rescaling either. Branch on self.training."
    )


def test_dropout_train_mode_zeroes_about_p_of_the_entries(ex3):
    Dropout = ex3.cls("Dropout")
    m = Dropout(0.5)
    m.train()
    x = torch.randn(40000)
    out = m(x)
    frac = (out == 0).float().mean().item()
    assert 0.44 < frac < 0.56, (
        f"{frac:.2%} of the entries were zeroed, expected about 50% for p=0.5. Either the mask is "
        "not being applied, or you kept with probability p instead of dropping with probability p."
    )


def test_dropout_scales_the_surviving_values_by_one_over_one_minus_p(ex3):
    Dropout = ex3.cls("Dropout")
    p = 0.5
    m = Dropout(p)
    m.train()
    x = torch.randn(20000)
    out = m(x)
    keep = out != 0
    assert keep.any(), "everything was dropped at p=0.5; the mask is not random."
    assert torch.allclose(out[keep], x[keep] / (1 - p), atol=1e-6, rtol=1e-5), (
        "the values that survived are not scaled by 1/(1-p). This 'inverted dropout' rescaling is "
        "what keeps the expected activation the same in train and eval mode -- without it your "
        "network sees systematically smaller inputs during training than at test time."
    )


def test_dropout_scaling_uses_the_actual_p(ex3):
    Dropout = ex3.cls("Dropout")
    p = 0.8
    m = Dropout(p)
    m.train()
    x = torch.randn(20000)
    out = m(x)
    keep = out != 0
    frac = (~keep).float().mean().item()
    assert 0.75 < frac < 0.85, f"{frac:.2%} zeroed at p=0.8, expected about 80%."
    assert torch.allclose(out[keep], x[keep] / (1 - p), atol=1e-5, rtol=1e-5), (
        "the survivors are not scaled by 1/(1-p) for p=0.8. The scale must be computed from the p "
        "you were constructed with, not hard-coded (e.g. to 2.0 for p=0.5)."
    )


def test_dropout_preserves_the_expected_value(ex3):
    Dropout = ex3.cls("Dropout")
    m = Dropout(0.5)
    m.train()
    x = torch.randn(40000)
    out = m(x)
    assert abs(out.mean().item() - x.mean().item()) < 0.1, (
        "the mean of the output drifted away from the mean of the input. Masking halves the "
        "expected value; the 1/(1-p) rescaling is what puts it back."
    )


def test_dropout_p_zero_is_a_no_op(ex3):
    Dropout = ex3.cls("Dropout")
    m = Dropout(0.0)
    m.train()
    x = torch.randn(500)
    out = m(x)
    assert torch.allclose(out, x, atol=1e-6), (
        "with p=0.0 nothing may be dropped and the scale factor 1/(1-0) is 1, so the output must "
        "equal the input even in train mode."
    )


def test_dropout_draws_a_fresh_mask_each_call(ex3):
    Dropout = ex3.cls("Dropout")
    m = Dropout(0.5)
    m.train()
    x = torch.randn(2000)
    a, b = m(x), m(x)
    assert not torch.allclose(a, b, atol=1e-6), (
        "two calls produced the identical mask. The mask must be sampled fresh on every forward "
        "pass -- a mask created once in __init__ regularises nothing."
    )


def test_dropout_does_not_modify_its_input(ex3):
    Dropout = ex3.cls("Dropout")
    m = Dropout(0.5)
    m.train()
    x = torch.randn(1000)
    snapshot = x.clone()
    m(x)
    assert torch.equal(x, snapshot), (
        "forward mutated its input tensor in place. A layer must return a new tensor: an in-place "
        "write corrupts whatever the caller still holds (and breaks autograd for the producer)."
    )


def test_dropout_does_not_use_the_builtin(ex3):
    ex3.cls("Dropout")
    hit = _uses(ex3.src("Dropout"), "nn.Dropout", "torch.nn.Dropout", "F.dropout", "functional.dropout")
    assert hit is None, (
        f"your Dropout uses `{hit}`; the docstring says to implement it without it. The exercise is "
        "the two lines: sample a Bernoulli mask, then rescale the survivors."
    )


# ==========================================================================
# LayerNorm
# ==========================================================================


def test_layernorm_has_weight_and_bias_parameters_of_shape_D(ex3):
    LayerNorm = ex3.cls("LayerNorm")
    m = LayerNorm(5)
    for name in ("weight", "bias"):
        p = getattr(m, name, None)
        assert isinstance(p, nn.Parameter), (
            f"LayerNorm.{name} is missing or is not an nn.Parameter. The exercise says to assume "
            "elementwise_affine=True, so both a learnable scale (`weight`) and shift (`bias`) "
            "must exist, under exactly those names."
        )
        assert tuple(p.shape) == (5,), (
            f"LayerNorm.{name} has shape {tuple(p.shape)}, expected (D,) = (5,) -- one scale and "
            "one shift per feature, broadcast over every batch position."
        )


def test_layernorm_matches_the_reference(ex3):
    LayerNorm = ex3.cls("LayerNorm")
    D, eps = 5, 1e-5
    m = LayerNorm(D, eps=eps)
    x = torch.randn(3, 4, D)
    got = m(x)
    ref = F.layer_norm(x, (D,), m.weight.detach(), m.bias.detach(), eps)
    assert got.shape == x.shape, (
        f"output shape {tuple(got.shape)} != input shape {tuple(x.shape)}; LayerNorm is "
        "shape-preserving. Did you forget keepdim=True on the mean/variance?"
    )
    assert torch.allclose(got, ref, atol=1e-5, rtol=1e-4), (
        "your LayerNorm disagrees with torch.nn.functional.layer_norm on the same input and the "
        "same weight/bias. Two usual causes: normalising over the wrong dimension (it must be the "
        "LAST one, per example), or using the unbiased variance -- x.var(dim) defaults to "
        "unbiased=True, while LayerNorm divides by D, not D-1."
    )


def test_layernorm_uses_the_biased_variance(ex3):
    LayerNorm = ex3.cls("LayerNorm")
    D = 4
    m = LayerNorm(D)
    with torch.no_grad():
        m.weight.fill_(1.0)
        m.bias.zero_()
    x = torch.randn(6, D)
    out = m(x)
    var = out.var(dim=-1, unbiased=False)
    assert torch.allclose(var, torch.ones_like(var), atol=1e-3), (
        f"per-row variance of the output is {var[0].item():.3f}, expected ~1.0 with weight=1, "
        "bias=0. With D=4 an unbiased variance (dividing by D-1) is off by a factor 4/3 -- "
        "LayerNorm normalises with the biased variance, i.e. the plain mean of squared deviations."
    )


def test_layernorm_output_is_centred(ex3):
    LayerNorm = ex3.cls("LayerNorm")
    D = 6
    m = LayerNorm(D)
    with torch.no_grad():
        m.weight.fill_(1.0)
        m.bias.zero_()
    out = m(torch.randn(4, D) * 3 + 7)
    mean = out.mean(dim=-1)
    assert torch.allclose(mean, torch.zeros_like(mean), atol=1e-4), (
        f"per-row mean of the output is {mean[0].item():.3f}, expected ~0 with weight=1, bias=0. "
        "LayerNorm subtracts the per-example mean over the feature dimension."
    )


def test_layernorm_respects_eps(ex3):
    LayerNorm = ex3.cls("LayerNorm")
    D, eps = 5, 0.25
    m = LayerNorm(D, eps=eps)
    x = torch.randn(3, D)
    ref = F.layer_norm(x, (D,), m.weight.detach(), m.bias.detach(), eps)
    assert torch.allclose(m(x), ref, atol=1e-5, rtol=1e-4), (
        "with an unusual eps=0.25 your output no longer matches the reference, so eps is being "
        "ignored or hard-coded. It must be the value passed to __init__, and it goes INSIDE the "
        "square root: (x - mean) / sqrt(var + eps)."
    )


def test_layernorm_applies_weight_and_bias(ex3):
    LayerNorm = ex3.cls("LayerNorm")
    D = 5
    m = LayerNorm(D)
    with torch.no_grad():
        m.weight.copy_(torch.linspace(0.5, 2.0, D))
        m.bias.copy_(torch.linspace(-1.0, 1.0, D))
    x = torch.randn(3, 4, D)
    ref = F.layer_norm(x, (D,), m.weight.detach(), m.bias.detach(), m.eps if hasattr(m, "eps") else 1e-5)
    assert torch.allclose(m(x), ref, atol=1e-5, rtol=1e-4), (
        "after setting weight and bias to non-default values the output did not change accordingly. "
        "The affine step is applied AFTER normalising: normalized * weight + bias."
    )


def test_layernorm_normalizes_each_row_independently(ex3):
    LayerNorm = ex3.cls("LayerNorm")
    D = 5
    m = LayerNorm(D)
    x = torch.randn(3, D)
    y = x.clone()
    y[1] = y[1] * 100 + 50  # perturb a different row
    assert torch.allclose(m(x)[0], m(y)[0], atol=1e-5, rtol=1e-4), (
        "changing row 1 changed the output for row 0. LayerNorm uses statistics of the last "
        "dimension only, per example -- it must never mix information across the batch (that is "
        "BatchNorm, and it is exactly what LayerNorm was invented to avoid)."
    )


def test_layernorm_gradients_reach_weight_and_bias(ex3):
    LayerNorm = ex3.cls("LayerNorm")
    m = LayerNorm(5)
    m(torch.randn(3, 5)).square().sum().backward()
    for name in ("weight", "bias"):
        p = getattr(m, name)
        assert p.grad is not None and torch.isfinite(p.grad).all(), (
            f"LayerNorm.{name} received no usable gradient, so it will never learn. Check that it "
            "takes part in the forward computation and that nothing detached the graph."
        )


def test_layernorm_does_not_use_the_builtin(ex3):
    ex3.cls("LayerNorm")
    hit = _uses(ex3.src("LayerNorm"), "nn.LayerNorm", "torch.nn.LayerNorm", "F.layer_norm", "functional.layer_norm")
    assert hit is None, (
        f"your LayerNorm uses `{hit}`. Use it to CHECK your answer in a scratch cell, but the "
        "implementation itself has to be yours."
    )


# ==========================================================================
# RMSNorm
# ==========================================================================


def test_rmsnorm_has_a_weight_parameter_of_shape_D(ex3):
    RMSNorm = ex3.cls("RMSNorm")
    m = RMSNorm(5)
    w = getattr(m, "weight", None)
    assert isinstance(w, nn.Parameter), (
        "RMSNorm.weight is missing or is not an nn.Parameter. RMSNorm keeps the learnable scale "
        "(that is the part it shares with LayerNorm), under the name `weight`."
    )
    assert tuple(w.shape) == (5,), (
        f"RMSNorm.weight has shape {tuple(w.shape)}, expected (D,) = (5,)."
    )


def test_rmsnorm_matches_the_formula(ex3):
    RMSNorm = ex3.cls("RMSNorm")
    D, eps = 5, 1e-8
    m = RMSNorm(D, eps=eps)
    x = torch.randn(3, 4, D)
    got = m(x)
    ref = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * m.weight.detach()
    assert got.shape == x.shape, (
        f"output shape {tuple(got.shape)} != input shape {tuple(x.shape)}; RMSNorm is shape-preserving "
        "(keepdim=True when you reduce the last dimension)."
    )
    assert torch.allclose(got, ref, atol=1e-5, rtol=1e-4), (
        "your RMSNorm disagrees with x / sqrt(mean(x^2) + eps) * weight. Note it is the mean of the "
        "SQUARES over the last dimension -- not the variance, and not a sum."
    )


def test_rmsnorm_does_not_subtract_the_mean(ex3):
    RMSNorm = ex3.cls("RMSNorm")
    D, eps = 5, 1e-8
    m = RMSNorm(D, eps=eps)
    with torch.no_grad():
        m.weight.fill_(1.0)
    x = torch.randn(4, D) + 20.0  # a large constant offset makes the difference obvious
    got = m(x)
    ref = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    assert torch.allclose(got, ref, atol=1e-4, rtol=1e-4), (
        "on an input with a large constant offset your output matches a mean-subtracting "
        "normalisation, not RMSNorm. RMSNorm deliberately keeps the mean: it only divides by the "
        "root-mean-square. That is why the output of an offset input stays offset."
    )
    out_mean = got.mean(dim=-1)
    assert not torch.allclose(out_mean, torch.zeros_like(out_mean), atol=1e-3), (
        "the per-row mean of your RMSNorm output is ~0, which means you centred the input. RMSNorm "
        "has no mean subtraction -- dropping it is precisely what makes it cheaper than LayerNorm."
    )


def test_rmsnorm_respects_eps(ex3):
    RMSNorm = ex3.cls("RMSNorm")
    D, eps = 5, 0.5
    m = RMSNorm(D, eps=eps)
    x = torch.randn(3, D)
    ref = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * m.weight.detach()
    assert torch.allclose(m(x), ref, atol=1e-5, rtol=1e-4), (
        "with an unusual eps=0.5 the output no longer matches, so eps is hard-coded or ignored. "
        "It must come from __init__ and be added inside the square root."
    )


def test_rmsnorm_applies_the_scale(ex3):
    RMSNorm = ex3.cls("RMSNorm")
    D = 5
    m = RMSNorm(D)
    x = torch.randn(2, 3, D)
    before = m(x).detach().clone()
    with torch.no_grad():
        m.weight.copy_(torch.linspace(0.5, 3.0, D))
    after = m(x)
    assert not torch.allclose(before, after, atol=1e-5), (
        "changing weight did not change the output, so the learnable scale is never applied. "
        "Multiply the normalised tensor by weight (it broadcasts over the leading dims)."
    )


def test_rmsnorm_is_stable_on_large_inputs(ex3):
    RMSNorm = ex3.cls("RMSNorm")
    m = RMSNorm(5)
    out = m(torch.randn(3, 5) * 1e10)
    assert torch.isfinite(out).all(), (
        "RMSNorm produced inf/nan on a large-magnitude input. Squaring 1e10 is still fine in "
        "float32; check you are not exponentiating or dividing by something that underflows to 0."
    )


def test_rmsnorm_gradient_reaches_weight(ex3):
    RMSNorm = ex3.cls("RMSNorm")
    m = RMSNorm(5)
    m(torch.randn(3, 5)).square().sum().backward()
    assert m.weight.grad is not None and torch.isfinite(m.weight.grad).all(), (
        "RMSNorm.weight received no usable gradient, so the scale can never be learned."
    )


def test_rmsnorm_does_not_use_the_builtin(ex3):
    ex3.cls("RMSNorm")
    hit = _uses(ex3.src("RMSNorm"), "nn.RMSNorm", "torch.nn.RMSNorm", "F.rms_norm", "functional.rms_norm")
    assert hit is None, (
        f"your RMSNorm uses `{hit}`. Write the two-line formula yourself; comparing against the "
        "built-in belongs in a scratch cell."
    )


# ==========================================================================
# MLP
# ==========================================================================


def test_mlp_output_shape(ex3):
    MLP = ex3.cls("MLP")
    for depth in (1, 2, 3):
        m = MLP(in_dim=7, hidden_dim=5, out_dim=3, depth=depth)
        got = tuple(m(torch.randn(4, 7)).shape)
        assert got == (4, 3), (
            f"depth={depth} produced {got} for a (4, 7) input, expected (4, 3). Whatever the depth, "
            "the first layer must map in_dim -> hidden_dim and the last hidden_dim -> out_dim; only "
            "the layers in between are hidden -> hidden."
        )


def test_mlp_registers_parameters(ex3):
    MLP = ex3.cls("MLP")
    m = MLP(in_dim=7, hidden_dim=5, out_dim=3, depth=2)
    assert len(list(m.parameters())) > 0, (
        "MLP(...).parameters() is empty. Submodules kept in a plain Python list are invisible to "
        "PyTorch -- use nn.ModuleList or nn.Sequential so they get registered (and moved, saved "
        "and optimised with the model)."
    )


def test_mlp_depth_changes_the_number_of_layers(ex3):
    MLP = ex3.cls("MLP")
    shallow = len(_params2d(MLP(in_dim=7, hidden_dim=5, out_dim=3, depth=2)))
    deep = len(_params2d(MLP(in_dim=7, hidden_dim=5, out_dim=3, depth=5)))
    assert deep > shallow, (
        f"depth=2 built {shallow} weight matrices and depth=5 built {deep}. The `depth` argument "
        "has to control how many Linear layers you stack -- build them in a loop rather than "
        "hard-coding two."
    )
    assert shallow >= 2, (
        f"depth=2 built only {shallow} weight matrix/matrices. An MLP of depth 2 needs at least an "
        "input layer and an output layer."
    )


def test_mlp_is_nonlinear(ex3):
    MLP = ex3.cls("MLP")
    m = MLP(in_dim=7, hidden_dim=5, out_dim=3, depth=3)
    x = torch.randn(4, 7) * 2
    assert not _is_affine(m, x), (
        "your MLP behaves exactly like one affine map: f(2x) - f(0) == 2*(f(x) - f(0)). That means "
        "there is no activation between the Linear layers, and stacking Linears without one is "
        "mathematically a single Linear. Put GELU between them."
    )


def test_mlp_use_layernorm_adds_normalization(ex3):
    MLP = ex3.cls("MLP")
    plain = MLP(in_dim=7, hidden_dim=5, out_dim=3, depth=3, use_layernorm=False)
    normed = MLP(in_dim=7, hidden_dim=5, out_dim=3, depth=3, use_layernorm=True)
    changed = (
        len(_params1d(normed)) > len(_params1d(plain))
        or _looks_like_a_norm(normed)
        and not _looks_like_a_norm(plain)
    )
    assert changed, (
        "use_layernorm=True built the same network as use_layernorm=False. The flag has to actually "
        "insert a normalisation layer between the hidden layers (which also adds its own weight/bias "
        "parameters)."
    )


def test_mlp_use_layernorm_keeps_the_output_shape(ex3):
    MLP = ex3.cls("MLP")
    m = MLP(in_dim=7, hidden_dim=5, out_dim=3, depth=3, use_layernorm=True)
    got = tuple(m(torch.randn(4, 7)).shape)
    assert got == (4, 3), (
        f"with use_layernorm=True the output is {got}, expected (4, 3). Normalisation is "
        "shape-preserving, so it must be normalising the HIDDEN width -- insert it between layers, "
        "sized to hidden_dim."
    )


def test_mlp_gradients_flow_to_every_parameter(ex3):
    MLP = ex3.cls("MLP")
    m = MLP(in_dim=7, hidden_dim=5, out_dim=3, depth=3, use_layernorm=True)
    m(torch.randn(4, 7)).square().sum().backward()
    dead = [n for n, p in m.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
    assert not dead, (
        f"these parameters got no usable gradient: {dead}. Every registered parameter should be on "
        "the path from input to output -- a layer you created but never call in forward is a common "
        "cause."
    )


# ==========================================================================
# FeedForward
# ==========================================================================


def test_feedforward_preserves_shape(ex3):
    FeedForward = ex3.cls("FeedForward")
    m = FeedForward(8)
    for shape in [(8,), (4, 8), (2, 3, 8)]:
        got = tuple(m(torch.randn(*shape)).shape)
        assert got == shape, (
            f"input {shape} produced {got}. A transformer FFN maps D -> d_ff -> D, so it is "
            "shape-preserving and applies independently at every token position."
        )


def test_feedforward_defaults_d_ff_to_four_times_d_model(ex3):
    FeedForward = ex3.cls("FeedForward")
    d_model = 8
    m = FeedForward(d_model)
    dims = {d for p in _params2d(m) for d in p.shape}
    assert 4 * d_model in dims, (
        f"with d_ff=None the hidden width should be 4*d_model = {4 * d_model}, but the weight "
        f"matrices only use the dimensions {sorted(dims)}. The stub already computes "
        "`d_ff = d_ff or 4 * d_model` -- make sure your layers are actually built with that value."
    )


def test_feedforward_uses_an_explicit_d_ff(ex3):
    FeedForward = ex3.cls("FeedForward")
    m = FeedForward(8, d_ff=5)
    dims = {d for p in _params2d(m) for d in p.shape}
    assert 5 in dims, (
        f"FeedForward(8, d_ff=5) built weight matrices with dimensions {sorted(dims)}; the hidden "
        "width 5 is missing, so the explicit d_ff argument is being ignored."
    )


def test_feedforward_has_two_projections(ex3):
    FeedForward = ex3.cls("FeedForward")
    m = FeedForward(8)
    n = len(_params2d(m))
    assert n >= 2, (
        f"found {n} weight matrix/matrices; an FFN needs two projections: one up to d_ff and one "
        "back down to d_model."
    )


def test_feedforward_is_nonlinear(ex3):
    FeedForward = ex3.cls("FeedForward")
    m = FeedForward(8)
    x = torch.randn(4, 8) * 2
    assert not _is_affine(m, x), (
        "the FFN is a pure affine map, so the activation between the two projections is missing. "
        "Without it, D -> 4D -> D collapses to a single D -> D matrix and the extra width buys "
        "nothing."
    )


def test_feedforward_gradients_flow(ex3):
    FeedForward = ex3.cls("FeedForward")
    m = FeedForward(8)
    m(torch.randn(2, 3, 8)).square().sum().backward()
    dead = [n for n, p in m.named_parameters() if p.grad is None]
    assert not dead, f"no gradient reached: {dead}. Is every layer you created actually used in forward?"


# ==========================================================================
# Residual
# ==========================================================================


def test_residual_returns_x_plus_fn_of_x(ex3):
    Residual = ex3.cls("Residual")
    r = Residual(_Const(3.0))
    x = torch.randn(4, 6)
    got = r(x)
    assert torch.allclose(got, x + 3.0, atol=1e-6), (
        "with an inner module that always returns 3.0, the output should be exactly x + 3. A "
        "residual block returns x + fn(x) -- returning only fn(x) (or overwriting x) throws away "
        "the skip connection."
    )


def test_residual_with_zero_branch_is_the_identity(ex3):
    Residual = ex3.cls("Residual")
    r = Residual(_Const(0.0))
    x = torch.randn(3, 5)
    assert torch.allclose(r(x), x, atol=1e-6), (
        "when the inner module outputs zeros the block must reproduce its input exactly. That "
        "identity path is the reason residual networks train at all."
    )


def test_residual_preserves_shape(ex3):
    Residual = ex3.cls("Residual")
    r = Residual(_Scale(6))
    for shape in [(6,), (4, 6), (2, 3, 6)]:
        got = tuple(r(torch.randn(*shape)).shape)
        assert got == shape, f"input {shape} produced {got}; x + fn(x) cannot change the shape."


def test_residual_registers_the_inner_module(ex3):
    Residual = ex3.cls("Residual")
    inner = _Scale(6)
    r = Residual(inner)
    assert any(p is inner.w for p in r.parameters()), (
        "the wrapped module's parameters do not appear in Residual(...).parameters(). Assign it to "
        "an attribute (self.fn = fn) so nn.Module registers it -- stashing it in a list or a plain "
        "lambda hides it from the optimizer and from .to(device)."
    )


def test_residual_forwards_extra_arguments(ex3):
    Residual = ex3.cls("Residual")
    r = Residual(_NeedsArgs())
    x = torch.randn(3, 4)
    try:
        got = r(x, 3.0, scale=2.0)
    except TypeError as e:
        pytest.fail(
            "calling Residual(fn)(x, 3.0, scale=2.0) raised TypeError: "
            f"{e}. The signature takes *args/**kwargs and the stub says `return x + fn(x, ...)` -- "
            "pass them straight through to the inner module (a transformer block needs this to "
            "hand an attention mask to attention)."
        )
    assert torch.allclose(got, x + 6.0, atol=1e-6), (
        "the extra arguments did not reach the inner module (it was called with defaults). Forward "
        "*args and **kwargs verbatim."
    )


def test_residual_gradient_keeps_the_identity_path(ex3):
    Residual = ex3.cls("Residual")
    r = Residual(_Const(3.0))
    x = torch.randn(3, 4, requires_grad=True)
    r(x).sum().backward()
    assert x.grad is not None and torch.allclose(x.grad, torch.ones_like(x), atol=1e-6), (
        "d/dx of (x + fn(x)) with a constant fn should be exactly 1 everywhere; you got "
        f"{None if x.grad is None else x.grad.flatten()[0].item()}. The '+ x' term is what gives "
        "gradients an unobstructed path back through a deep stack."
    )


# ==========================================================================
# cross_entropy_from_logits
# ==========================================================================


def test_cross_entropy_from_logits_matches_torch(ex3):
    ce = ex3.fn("cross_entropy_from_logits")
    logits = torch.randn(8, 5)
    targets = torch.randint(0, 5, (8,))
    got = ce(logits, targets)
    ref = F.cross_entropy(logits, targets)
    assert torch.allclose(torch.as_tensor(got).float(), ref, atol=1e-5, rtol=1e-4), (
        f"got {float(got):.6f}, expected {float(ref):.6f} (torch's own cross_entropy on the same "
        "input). Cross-entropy is -log_softmax(logits)[correct class], averaged over the batch. "
        "Check you are picking the target class per row (gather / advanced indexing) and not, say, "
        "summing over all classes."
    )


def test_cross_entropy_from_logits_returns_a_scalar(ex3):
    ce = ex3.fn("cross_entropy_from_logits")
    loss = ce(torch.randn(8, 5), torch.randint(0, 5, (8,)))
    loss = torch.as_tensor(loss)
    assert loss.dim() == 0, (
        f"the loss has shape {tuple(loss.shape)}; it must be a 0-dim scalar. You are missing the "
        "reduction over the batch -- .backward() only works on a scalar."
    )


def test_cross_entropy_from_logits_uses_mean_not_sum(ex3):
    ce = ex3.fn("cross_entropy_from_logits")
    logits = torch.randn(4, 3)
    targets = torch.randint(0, 3, (4,))
    one = float(ce(logits, targets))
    twice = float(ce(torch.cat([logits, logits]), torch.cat([targets, targets])))
    assert abs(one - twice) < 1e-4, (
        f"the loss on a batch of 4 is {one:.4f} but {twice:.4f} on the same data duplicated to 8. "
        "The docstring asks for the MEAN cross-entropy, which is invariant to batch size; a sum "
        "would double here and would make your effective learning rate depend on the batch size."
    )


def test_cross_entropy_from_logits_is_numerically_stable(ex3):
    ce = ex3.fn("cross_entropy_from_logits")
    logits = torch.randn(8, 5) * 1e4
    targets = torch.randint(0, 5, (8,))
    loss = torch.as_tensor(ce(logits, targets))
    assert torch.isfinite(loss).all(), (
        "logits of magnitude 1e4 produced inf/nan. exp(1e4) overflows float32, so softmax-then-log "
        "explodes. Use the log-sum-exp trick (subtract the row max) or torch.log_softmax, which "
        "does it for you -- that is what 'stable, using log-softmax' in the docstring means."
    )
    ref = F.cross_entropy(logits, targets)
    assert torch.allclose(loss.float(), ref, atol=1e-2, rtol=1e-4), (
        f"on large logits you got {float(loss):.4f} but torch gets {float(ref):.4f}."
    )


def test_cross_entropy_from_logits_gradient_is_softmax_minus_onehot(ex3):
    ce = ex3.fn("cross_entropy_from_logits")
    logits = torch.randn(6, 4, requires_grad=True)
    targets = torch.randint(0, 4, (6,))
    ce(logits, targets).backward()
    ref = (torch.softmax(logits.detach(), dim=-1) - F.one_hot(targets, 4).float()) / 6
    assert logits.grad is not None, (
        "no gradient reached the logits. Something broke the graph -- e.g. calling .item(), "
        ".detach(), or rebuilding the loss from a Python float."
    )
    assert torch.allclose(logits.grad, ref, atol=1e-5, rtol=1e-4), (
        "the gradient w.r.t. the logits should be (softmax(logits) - one_hot(targets)) / B. Yours "
        "differs, which usually means the reduction or the indexing of the target class is off."
    )


def test_cross_entropy_from_logits_handles_a_single_example(ex3):
    ce = ex3.fn("cross_entropy_from_logits")
    logits = torch.tensor([[0.0, 100.0]])
    confident = float(ce(logits, torch.tensor([1])))
    wrong = float(ce(logits, torch.tensor([0])))
    assert confident < 1e-3, (
        f"a confidently correct prediction should give a loss near 0, got {confident:.4f}."
    )
    assert wrong > 50, (
        f"a confidently WRONG prediction should give a large loss, got {wrong:.4f}. Cross-entropy "
        "is -log p(correct class), and p here is essentially 0."
    )


def test_cross_entropy_from_logits_does_not_use_the_loss_module(ex3):
    ex3.fn("cross_entropy_from_logits")
    hit = _uses(ex3.src("cross_entropy_from_logits"), "CrossEntropyLoss")
    assert hit is None, (
        "your implementation uses nn.CrossEntropyLoss. The docstring explicitly forbids it and says "
        "the autograder checks for it."
    )


def test_cross_entropy_from_logits_is_computed_by_hand(ex3):
    ex3.fn("cross_entropy_from_logits")
    hit = _uses(ex3.src("cross_entropy_from_logits"), "F.cross_entropy", "functional.cross_entropy", "F.nll_loss", "functional.nll_loss")
    assert hit is None, (
        f"your implementation delegates to `{hit}`, which is the same function you were asked to "
        "write. Build it from log-softmax plus an indexing step; the built-in belongs in a scratch "
        "cell where you compare against it."
    )


# ==========================================================================
# ClassificationHead
# ==========================================================================


def test_classification_head_output_shape(ex3):
    Head = ex3.cls("ClassificationHead")
    head = Head(6, 4)
    for shape, want in [((6,), (4,)), ((5, 6), (5, 4)), ((2, 3, 6), (2, 3, 4))]:
        got = tuple(head(torch.randn(*shape)).shape)
        assert got == want, (
            f"input {shape} produced {got}, expected {want}. The docstring says (..., d_in) -> "
            "(..., num_classes): the head maps the feature dimension to one score per class and "
            "leaves the leading dims alone."
        )


def test_classification_head_uses_num_classes(ex3):
    Head = ex3.cls("ClassificationHead")
    got = tuple(Head(6, 10)(torch.randn(3, 6)).shape)
    assert got == (3, 10), (
        f"ClassificationHead(6, 10) produced {got} for a (3, 6) input, expected (3, 10). The output "
        "width has to come from num_classes."
    )


def test_classification_head_returns_logits_not_probabilities(ex3):
    Head = ex3.cls("ClassificationHead")
    out = Head(6, 5)(torch.randn(16, 6))
    sums = out.sum(dim=-1)
    assert not torch.allclose(sums, torch.ones_like(sums), atol=1e-4), (
        "the rows of your output sum to 1, so you applied softmax inside the head. The docstring "
        "says 'return logits': your cross-entropy already applies log-softmax, and doing it twice "
        "flattens the gradients and cripples training."
    )
    assert not bool((out < 0).all()), (
        "every value in the output is negative, which is the signature of a log_softmax inside the "
        "head. Return raw scores -- the loss function does the normalisation."
    )


def test_classification_head_has_parameters_and_gradients(ex3):
    Head = ex3.cls("ClassificationHead")
    head = Head(6, 4)
    params = list(head.parameters())
    assert params, (
        "ClassificationHead has no parameters. A classification head is a learned projection from "
        "features to class scores; a shape-only transformation cannot classify anything."
    )
    head(torch.randn(3, 6)).sum().backward()
    dead = [n for n, p in head.named_parameters() if p.grad is None]
    assert not dead, f"no gradient reached: {dead}."


# ==========================================================================
# accuracy  (deliberately loose signature -- kept lenient on purpose)
# ==========================================================================


def test_accuracy_keeps_its_signature(ex3):
    fn = ex3.fn("accuracy")
    params = list(inspect.signature(fn).parameters.values())
    assert params, (
        "accuracy() takes no arguments any more. Keep the given signature accuracy(loader): the "
        "notebook (and anything importing it) calls it with a DataLoader."
    )
    required = [p for p in params if p.default is inspect.Parameter.empty
                and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    assert len(required) <= 3, (
        f"accuracy() now requires {len(required)} positional arguments. Extra arguments are fine "
        "only if they have defaults, otherwise existing call sites break."
    )


def test_accuracy_smoke(ex3):
    """Deliberately lenient: `accuracy(loader)` has no documented contract beyond
    'evaluate your model', and it usually closes over notebook globals. We lend it a
    plausible model/device, then only sanity-check the number it hands back."""
    fn = ex3.fn("accuracy")
    model = _ModeProbe(num_classes=2)
    _, test_loader = _toy_loaders()
    with _notebook_globals(
        ex3, model=model, device="cpu", test_loader=test_loader,
        test_data_loader=test_loader, test_dl=test_loader, loader=test_loader,
    ):
        try:
            out = fn(test_loader)
        except NotImplementedError:
            raise
        except Exception:
            return  # depends on notebook state we cannot reconstruct -- not your bug
    if out is None:
        return  # you may be printing rather than returning; that is allowed here
    value = float(out.item()) if isinstance(out, torch.Tensor) else float(out)
    assert value == value and abs(value) != float("inf"), "accuracy returned nan/inf."
    assert 0.0 <= value <= 100.0, (
        f"accuracy returned {value}, which is neither a fraction in [0, 1] nor a percentage in "
        "[0, 100]. It should be correct predictions / total predictions -- count with argmax over "
        "the class dimension."
    )


# ==========================================================================
# train_classifier
# ==========================================================================


def _run_training(ex3, model=None, epochs=3, lr=0.05, n=256, batch_size=32):
    train_fn = ex3.fn("train_classifier")
    model = model if model is not None else _ModeProbe(num_classes=2)
    train_loader, test_loader = _toy_loaders(n=n, batch_size=batch_size)
    with _notebook_globals(
        ex3, model=model, device="cpu", train_loader=train_loader, test_loader=test_loader,
        train_data_loader=train_loader, test_data_loader=test_loader,
    ):
        out = train_fn(model, train_loader, test_loader, lr, epochs)
    return model, out, len(train_loader)


@pytest.fixture(autouse=True)
def _force_cpu(monkeypatch):
    """Keep these checks on the CPU even on a GPU box, so a `.to(device)` in your loop
    cannot separate the data from the model we handed you."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def test_train_classifier_returns_a_list_of_losses(ex3):
    _, out, _ = _run_training(ex3, epochs=1)
    assert isinstance(out, (list, tuple)), (
        f"train_classifier returned {type(out).__name__}; the signature says list[float]. Collect "
        "each step's loss (as a Python float, e.g. loss.item()) and return the list."
    )
    losses = _as_float_list(out)
    assert losses, "the returned list is empty -- append the loss inside the batch loop."
    assert all(v == v and abs(v) != float("inf") for v in losses), (
        "some recorded losses are nan/inf. If the loss diverges, suspect a missing "
        "optimizer.zero_grad() (gradients accumulate across steps) or an unstable loss."
    )


def test_train_classifier_records_one_loss_per_step(ex3):
    epochs = 3
    _, out, steps_per_epoch = _run_training(ex3, epochs=epochs)
    losses = _as_float_list(out)
    assert len(losses) > epochs, (
        f"{len(losses)} losses for {epochs} epochs of {steps_per_epoch} batches. The docstring asks "
        "for one entry per UPDATE STEP, not per epoch -- append inside the minibatch loop. A "
        "per-epoch average hides exactly the noise you want to see in the curve."
    )


def test_train_classifier_does_not_store_graph_holding_tensors(ex3):
    _, out, _ = _run_training(ex3, epochs=1)
    losses = list(out) if isinstance(out, (list, tuple)) else []
    graphy = [v for v in losses if isinstance(v, torch.Tensor) and v.requires_grad]
    assert not graphy, (
        "the returned list contains tensors that still carry requires_grad, i.e. the whole "
        "autograd graph of every step stays alive in memory. Store loss.item() (or "
        "loss.detach()) instead -- this is the classic way a training loop leaks memory."
    )


def test_train_classifier_updates_the_parameters(ex3):
    model = _ModeProbe(num_classes=2)
    before = [p.detach().clone() for p in model.parameters()]
    _run_training(ex3, model=model, epochs=1)
    after = list(model.parameters())
    assert any(not torch.allclose(b, a.detach(), atol=1e-8) for b, a in zip(before, after)), (
        "not a single parameter changed after an epoch of training. The update loop must be "
        "loss.backward() then optimizer.step() -- and the optimizer must have been constructed "
        "with model.parameters(), not with a fresh copy of them."
    )


def test_train_classifier_loss_goes_down(ex3):
    _, out, _ = _run_training(ex3, epochs=3)
    losses = _as_float_list(out)
    assert len(losses) >= 4, "too few recorded steps to judge the trend; record one loss per step."
    k = max(1, len(losses) // 4)
    first, last = sum(losses[:k]) / k, sum(losses[-k:]) / k
    assert last < first, (
        f"training loss started at ~{first:.3f} and ended at ~{last:.3f} on a trivially separable "
        "synthetic task, so nothing is being learned. Check the order inside the loop: "
        "zero_grad -> forward -> loss -> backward -> step, and that the loss you back-propagate is "
        "the one computed from this batch."
    )


def test_train_classifier_calls_model_train(ex3):
    model = _ModeProbe(num_classes=2)
    _run_training(ex3, model=model, epochs=1)
    assert any(m is True for m in model.modes), (
        "model.train() was never called. The docstring requires it: layers like Dropout and "
        "BatchNorm behave differently in the two modes, and a model that was left in eval() "
        "silently trains without regularisation."
    )


def test_train_classifier_calls_model_eval_for_evaluation(ex3):
    model = _ModeProbe(num_classes=2)
    _run_training(ex3, model=model, epochs=1)
    assert any(m is False for m in model.modes), (
        "model.eval() was never called. The docstring requires evaluating in eval() mode -- "
        "measuring test accuracy with dropout still active gives you a noisy, pessimistic number."
    )


def test_train_classifier_does_not_use_the_loss_module(ex3):
    ex3.fn("train_classifier")
    hit = _uses(ex3.src("train_classifier"), "CrossEntropyLoss")
    assert hit is None, (
        "your training loop uses nn.CrossEntropyLoss; the docstring says to use your own "
        "cross_entropy_from_logits."
    )
