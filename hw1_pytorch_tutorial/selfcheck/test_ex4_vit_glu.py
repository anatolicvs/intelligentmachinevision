"""Self-check for ex4: a tiny ViT plus the GLU feed-forward ablation.

    PASSED   the contract holds
    FAILED   you implemented it, but part of the contract is broken - read the message
    SKIPPED  still a TODO

Nothing here downloads MNIST. Every test runs on synthetic (B, 1, 28, 28) tensors and a
two-batch fake loader, so the whole file takes a couple of seconds.

ex4 is deliberately open-ended: you choose the GLU variants, the pooling, the metric keys.
So these tests check *structure and invariants* - token layout, residuals, gradient flow,
parameter budgets, batch independence - and never one particular design choice. Where the
exercise lets you name things (variant strings, mlp_kind strings, dict keys), the tests
discover your names from your own notebook instead of dictating them.
"""

from __future__ import annotations

import ast
import json

import pytest
import torch
import torch.nn as nn

# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------

MNIST_SIDE = 28
N_CLASSES = 10


def _img(b: int = 3, side: int = MNIST_SIDE, seed: int = 0) -> torch.Tensor:
    """A fake batch of MNIST-shaped images: (B, 1, 28, 28)."""
    g = torch.Generator().manual_seed(seed)
    return torch.randn(b, 1, side, side, generator=g)


def _tensor(out, what: str):
    """Fail with a teaching message if `out` is not a Tensor."""
    if isinstance(out, (tuple, list)):
        pytest.fail(
            f"{what} returned a {type(out).__name__} of {len(out)} items, not a Tensor.\n"
            "nn.MultiheadAttention returns the PAIR (attn_output, attn_weights). Returning "
            "that pair straight through leaks a tuple into the next layer - take the first "
            "element (or pass need_weights=False and index [0])."
        )
    if not isinstance(out, torch.Tensor):
        pytest.fail(
            f"{what} returned {type(out).__name__}, not a torch.Tensor. "
            "(A forward that still ends in `return None` has not been filled in.)"
        )
    return out


def _weight_numel(mod: nn.Module) -> int:
    """Elements in the 2-D parameters, i.e. the projection matrices (biases excluded)."""
    return sum(p.numel() for p in mod.parameters() if p.dim() == 2)


def _linear_shapes(mod: nn.Module):
    return [(m.in_features, m.out_features) for m in mod.modules() if isinstance(m, nn.Linear)]


def _is_affine(mod: nn.Module, x: torch.Tensor) -> bool:
    """True if mod behaves like an affine map, i.e. the activation is missing.

    For an affine f, f(2x) - f(0) == 2 * (f(x) - f(0)) exactly; any real nonlinearity
    breaks that by orders of magnitude more than float32 noise.
    """
    mod.eval()
    with torch.no_grad():
        f0 = _tensor(mod(torch.zeros_like(x)), type(mod).__name__)
        f1 = _tensor(mod(x), type(mod).__name__)
        f2 = _tensor(mod(2 * x), type(mod).__name__)
    return torch.allclose(f2 - f0, 2 * (f1 - f0), atol=1e-4, rtol=1e-4)


def _grad_reaches_params(mod: nn.Module, x: torch.Tensor) -> bool:
    mod.zero_grad(set_to_none=True)
    out = _tensor(mod(x), type(mod).__name__)
    out.sum().backward()
    return any(
        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
        for p in mod.parameters()
    )


def _make(cls_, kwargs: dict, order: list[str]):
    """Construct with keywords (the signature the notebook ships); fall back to positional."""
    try:
        return cls_(**kwargs)
    except TypeError:
        return cls_(*[kwargs[k] for k in order])


# -- discovering the names YOU chose ----------------------------------------------------

_JUNK = {"cpu", "cuda", "mps", "data", "./data", "train", "test", "mean", "cls", "sum"}
_GLU_GUESSES = [
    "geglu", "swiglu", "reglu", "bilinear", "glu", "gated", "gated_gelu",
    "gelu", "silu", "swish", "relu", "sigmoid", "tanh",
    "GEGLU", "SwiGLU", "ReGLU", "GLU", "GeGLU",
]
_KIND_GUESSES = ["ffn", "baseline", "mlp", "vanilla", "standard", "gelu", "none"] + _GLU_GUESSES


def _notebook_code(ex) -> str:
    try:
        doc = json.loads(ex.path.read_text())
    except Exception:  # pragma: no cover - notebook always exists if the fixture loaded
        return ""
    return "\n".join(
        "".join(c.get("source", [])) for c in doc.get("cells", []) if c.get("cell_type") == "code"
    )


def _string_literals(ex) -> list[str]:
    """Short string literals written anywhere in the notebook's code cells.

    This is how the tests learn the variant / mlp_kind names you picked, instead of
    forcing a vocabulary on you.
    """
    found: list[str] = []
    try:
        tree = ast.parse(_notebook_code(ex))
    except SyntaxError:
        return found
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            s = node.value.strip()
            if 1 <= len(s) <= 24 and not any(ch in s for ch in " \n\t/.:%{}"):
                if s.lower() not in _JUNK:
                    found.append(s)
    return found


def _dedup(seq):
    seen, out = set(), []
    for s in seq:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _variant_candidates(ex) -> list[str]:
    return _dedup(_string_literals(ex) + _GLU_GUESSES)[:40]


def _kind_candidates(ex) -> list[str]:
    runs = ex.raw("runs")
    named = [r for r in runs if isinstance(r, str)] if isinstance(runs, (list, tuple)) else []
    return _dedup(named + _string_literals(ex) + _KIND_GUESSES)[:40]


def _probe(names, build, run):
    """Try every candidate name; return (working, n_todo, errors).

    `working` is a list of (name, object, output). Anything that blows up is recorded
    rather than raised, so an unsupported name is simply "not one of yours".
    """
    working, n_todo, errors = [], 0, {}
    for name in names:
        try:
            torch.manual_seed(1234)  # identical init for every candidate -> comparable outputs
            obj = build(name)
            out = run(obj)
        except NotImplementedError:
            n_todo += 1
            continue
        except Exception as e:  # unsupported variant name, bad kwargs, ...
            errors[name] = f"{type(e).__name__}: {e}"
            continue
        working.append((name, obj, out))
    return working, n_todo, errors


def _distinct_pair(working, atol=1e-6):
    """Two entries whose outputs differ -> genuinely different functions."""
    for i in range(len(working)):
        for j in range(i + 1, len(working)):
            a, b = working[i], working[j]
            ya, yb = a[2], b[2]
            if not isinstance(ya, torch.Tensor) or not isinstance(yb, torch.Tensor):
                continue
            if ya.shape != yb.shape or not torch.allclose(ya, yb, atol=atol):
                return a[0], b[0]
    return None


# --------------------------------------------------------------------------------------
# patchify
# --------------------------------------------------------------------------------------

def _as_token_matrix(out, B: int, N: int, P: int, patch_size: int):
    """Accept (B,N,P*P) or (B,N,P,P) (with an optional channel axis) -> (B, N, P*P)."""
    t = _tensor(out, "patchify")
    while t.dim() > 3 and 1 in list(t.shape[1:]):
        t = t.squeeze(1 + list(t.shape[1:]).index(1))
    if tuple(t.shape) == (B, N, P * P):
        return t
    if tuple(t.shape) == (B, N, P, P):
        return t.reshape(B, N, P * P)
    pytest.fail(
        f"patchify(x, patch_size={patch_size}) on x of shape ({B}, 1, 28, 28) returned "
        f"{tuple(t.shape)}.\n"
        f"A 28x28 image cut into non-overlapping {patch_size}x{patch_size} patches gives a "
        f"{MNIST_SIDE // patch_size}x{MNIST_SIDE // patch_size} grid = {N} tokens, each holding "
        f"{P * P} pixels: expected ({B}, {N}, {P * P}) (or ({B}, {N}, {P}, {P})).\n"
        "The batch axis stays first, the token axis is second - PatchEmbed is fed (B, N, "
        "patch_dim) next."
    )


def _coord_image(B: int, side: int = MNIST_SIDE) -> torch.Tensor:
    """Pixel (r, c) of image b carries the value b*10000 + r*side + c.

    Every pixel is therefore self-identifying, so we can see exactly which pixels ended up
    in which token - the shape can be right while the content is scrambled.
    """
    rc = torch.arange(side).view(side, 1) * side + torch.arange(side).view(1, side)
    x = rc.float().view(1, 1, side, side).repeat(B, 1, 1, 1)
    return x + torch.arange(B).view(B, 1, 1, 1).float() * 10000.0


def _blocks(B: int, patch_size: int, side: int = MNIST_SIDE):
    """The ground-truth patches of _coord_image, in row-major grid order."""
    img = _coord_image(B, side)[:, 0]
    g = side // patch_size
    out = []
    for b in range(B):
        rows = []
        for gr in range(g):
            for gc in range(g):
                blk = img[b, gr * patch_size:(gr + 1) * patch_size,
                          gc * patch_size:(gc + 1) * patch_size]
                rows.append(blk.reshape(-1))
        out.append(torch.stack(rows))
    return torch.stack(out)  # (B, N, P*P)


def test_patchify_shape_patch4(ex4):
    fn = ex4.fn("patchify")
    x = _img(3)
    tok = _as_token_matrix(fn(x, 4), 3, 49, 4, 4)
    assert tuple(tok.shape) == (3, 49, 16)


def test_patchify_shape_patch7(ex4):
    fn = ex4.fn("patchify")
    x = _img(2)
    tok = _as_token_matrix(fn(x, 7), 2, 16, 7, 7)
    assert tuple(tok.shape) == (2, 16, 49), (
        "patch_size=7 gives a 4x4 grid = 16 tokens of 49 pixels. patchify must derive the "
        "grid from patch_size; nothing may be hard-coded to 4 or to 49."
    )


def test_patchify_tokens_are_whole_patches(ex4):
    """THE classic ViT bug: a bare .reshape(B, N, P*P) has the right shape, wrong pixels."""
    fn = ex4.fn("patchify")
    P, B = 4, 2
    x = _coord_image(B)
    got = _as_token_matrix(fn(x, P), B, 49, P, P)
    want = _blocks(B, P)
    for b in range(B):
        got_rows = sorted(tuple(r.tolist()) for r in got[b].sort(dim=-1).values)
        want_rows = sorted(tuple(r.tolist()) for r in want[b].sort(dim=-1).values)
        if got_rows != want_rows:
            bad = next((i for i, r in enumerate(got[b])
                        if tuple(r.sort().values.tolist()) not in
                        {tuple(w.sort().values.tolist()) for w in want[b]}), 0)
            pytel = got[b][bad].tolist()
            pytest.fail(
                "Every token must hold one whole {p}x{p} patch. In image {b}, token {i} holds "
                "the pixels {v} ...\n"
                "The image was built so pixel (r, c) equals r*28 + c (+10000 per batch item), "
                "so token {i} should hold the {p}x{p} block at grid position "
                "({gr}, {gc}) - values {w} ...\n"
                "Reshaping straight from (B, 1, 28, 28) to (B, 49, 16) walks the pixels in "
                "row-major order and slices the image into ROW STRIPS, not squares. You have to "
                "split BOTH spatial axes into (grid, patch) first and then move the two patch "
                "axes next to each other (a permute / a movedim) before flattening.".format(
                    p=P, b=b, i=bad, v=[round(v, 1) for v in pytel[:6]],
                    gr=bad // 7, gc=bad % 7,
                    w=[round(v, 1) for v in want[b][bad].tolist()[:6]],
                )
            )


def test_patchify_token_order_follows_the_patch_grid(ex4):
    """Token n must be grid cell n, scanning the patch grid (row-major or column-major)."""
    fn = ex4.fn("patchify")
    P, B = 4, 1
    x = _coord_image(B)
    got = _as_token_matrix(fn(x, P), B, 49, P, P)[0].sort(dim=-1).values
    row_major = _blocks(B, P)[0].sort(dim=-1).values
    g = MNIST_SIDE // P
    col_major = row_major.view(g, g, -1).transpose(0, 1).reshape(g * g, -1)
    ok = torch.allclose(got, row_major) or torch.allclose(got, col_major)
    assert ok, (
        "The 49 patches are all present but not in grid order: token n has to be the n-th cell "
        "of the 7x7 patch grid (scanning rows, the ViT convention). Token order is what your "
        "PositionalEmbedding table is indexed by, so an interleaved order silently teaches the "
        "model the wrong geometry. Check the order of the axes you permute before flattening."
    )


def test_patchify_preserves_dtype(ex4):
    fn = ex4.fn("patchify")
    x = _img(2).double()
    out = _tensor(fn(x, 4), "patchify")
    assert out.dtype == torch.float64, (
        f"patchify returned dtype {out.dtype} for a float64 input. Tokenizing is pure "
        "rearrangement: reshape/permute/unfold all keep the input's dtype and device. Getting "
        "float32 back means the values went through a new tensor constructor somewhere."
    )


def test_patchify_is_differentiable(ex4):
    fn = ex4.fn("patchify")
    x = _img(2).requires_grad_(True)
    out = _tensor(fn(x, 4), "patchify")
    out.sum().backward()
    assert x.grad is not None and x.grad.abs().sum() > 0, (
        "No gradient reached the image through patchify. Tokenization sits inside the model, so "
        "it must stay in the autograd graph - .detach(), .numpy(), torch.tensor(...) or a "
        "no_grad block would cut it."
    )


def test_patchify_does_not_modify_its_input(ex4):
    fn = ex4.fn("patchify")
    x = _img(2)
    before = x.clone()
    fn(x, 4)
    assert torch.equal(x, before), (
        "patchify modified the image it was handed. Tokenizing must be out-of-place: the "
        "caller (and the next layer, and the dataloader's batch) still needs the original."
    )


# --------------------------------------------------------------------------------------
# PatchEmbed
# --------------------------------------------------------------------------------------

def _patch_embed(ex4, patch_dim=16, d_model=32):
    cls_ = ex4.cls("PatchEmbed")
    return _make(cls_, {"patch_dim": patch_dim, "d_model": d_model}, ["patch_dim", "d_model"])


def test_PatchEmbed_maps_patch_dim_to_d_model(ex4):
    m = _patch_embed(ex4, 16, 32)
    m.eval()
    x = torch.randn(3, 49, 16)
    with torch.no_grad():
        out = _tensor(m(x), "PatchEmbed.forward")
    assert tuple(out.shape) == (3, 49, 32), (
        f"PatchEmbed(patch_dim=16, d_model=32) turned (3, 49, 16) into {tuple(out.shape)}; "
        "expected (3, 49, 32). It projects each patch VECTOR to the model width and leaves the "
        "batch and token axes alone."
    )


def test_PatchEmbed_has_learnable_projection(ex4):
    m = _patch_embed(ex4, 16, 32)
    params = [p for p in m.parameters() if p.requires_grad]
    assert params, (
        "PatchEmbed has no learnable parameters. ViT's patch embedding is a *trainable* "
        "projection of the flattened patch - a fixed reshape would carry no learning."
    )
    assert _weight_numel(m) >= 16 * 32, (
        f"PatchEmbed's projection matrices hold {_weight_numel(m)} weights, fewer than the "
        f"{16 * 32} a patch_dim=16 -> d_model=32 map needs. Check which two numbers you handed "
        "to the layer, and in which order."
    )


def test_PatchEmbed_is_applied_per_token(ex4):
    """The same projection for every token: permuting tokens must permute the output."""
    m = _patch_embed(ex4, 16, 32)
    m.eval()
    x = torch.randn(2, 49, 16)
    perm = torch.randperm(49)
    with torch.no_grad():
        a = _tensor(m(x), "PatchEmbed.forward")[:, perm]
        b = _tensor(m(x[:, perm]), "PatchEmbed.forward")
    assert torch.allclose(a, b, atol=1e-5), (
        "PatchEmbed is not token-wise: embedding shuffled tokens gave something other than the "
        "shuffled embeddings. Each token must be projected independently (nn.Linear already "
        "does this over any leading axes) - flattening the tokens into the feature axis mixes "
        "patches together."
    )


def test_PatchEmbed_keeps_batch_items_independent(ex4):
    m = _patch_embed(ex4, 16, 32)
    m.eval()
    x = torch.randn(4, 49, 16)
    with torch.no_grad():
        full = _tensor(m(x), "PatchEmbed.forward")
        single = _tensor(m(x[:1]), "PatchEmbed.forward")
    assert torch.allclose(full[0], single[0], atol=1e-5), (
        "The embedding of image 0 changed when other images shared the batch. Nothing in a "
        "patch embedding may look across the batch axis (a normalisation over the wrong dim is "
        "the usual culprit)."
    )


def test_PatchEmbed_accepts_any_token_count(ex4):
    """It is told patch_dim and d_model only - never how many tokens will arrive."""
    m = _patch_embed(ex4, 49, 32)
    m.eval()
    with torch.no_grad():
        a = _tensor(m(torch.randn(2, 16, 49)), "PatchEmbed.forward")
        b = _tensor(m(torch.randn(2, 4, 49)), "PatchEmbed.forward")
    assert tuple(a.shape) == (2, 16, 32) and tuple(b.shape) == (2, 4, 32), (
        f"PatchEmbed handled 16 tokens as {tuple(a.shape)} and 4 tokens as {tuple(b.shape)}. "
        "The number of tokens is not part of its signature, so it must work for any of them - "
        "only patch_dim (the last axis) is fixed."
    )


def test_PatchEmbed_gradients_flow(ex4):
    m = _patch_embed(ex4, 16, 32)
    assert _grad_reaches_params(m, torch.randn(2, 49, 16)), (
        "No gradient reached PatchEmbed's parameters. The projection has to be a registered "
        "submodule/nn.Parameter used inside forward - a plain tensor created in __init__ is "
        "invisible to the optimizer."
    )


# --------------------------------------------------------------------------------------
# PositionalEmbedding
# --------------------------------------------------------------------------------------

def _pos_embed(ex4, num_tokens=49, d_model=32):
    cls_ = ex4.cls("PositionalEmbedding")
    return _make(cls_, {"num_tokens": num_tokens, "d_model": d_model}, ["num_tokens", "d_model"])


def _randomize_table(m, num_tokens, d_model):
    """Fill any position table with known non-zero values (zeros are a common init)."""
    found = False
    with torch.no_grad():
        for t in list(m.parameters()) + list(m.buffers()):
            if t.numel() == num_tokens * d_model:
                t.copy_(torch.randn_like(t.float()).to(t.dtype))
                found = True
    return found


def test_PositionalEmbedding_preserves_shape(ex4):
    m = _pos_embed(ex4, 49, 32)
    m.eval()
    x = torch.randn(3, 49, 32)
    with torch.no_grad():
        out = _tensor(m(x), "PositionalEmbedding.forward")
    assert tuple(out.shape) == (3, 49, 32), (
        f"PositionalEmbedding turned (3, 49, 32) into {tuple(out.shape)}. ViT *adds* position "
        "information to the token embeddings, so the shape is unchanged - concatenating would "
        "change d_model and break every block downstream."
    )


def test_PositionalEmbedding_owns_a_learnable_table(ex4):
    m = _pos_embed(ex4, 49, 32)
    params = [p for p in m.parameters() if p.requires_grad]
    want = 49 * 32
    ok = [p for p in params if p.numel() == want and p.shape[-1] == 32]
    assert ok, (
        f"PositionalEmbedding(num_tokens=49, d_model=32) should own a learnable table of "
        f"{want} numbers - one d_model-vector per token position, shape (49, 32) (a leading 1 "
        "for broadcasting is fine).\n"
        f"Learnable parameters found: {[tuple(p.shape) for p in params]}; "
        f"buffers found: {[tuple(b.shape) for b in m.buffers()]}.\n"
        "ViT learns its position embeddings (nn.Parameter); the fixed sinusoidal table is the "
        "original-Transformer choice, and a register_buffer is not trained."
    )


def test_PositionalEmbedding_is_not_a_no_op(ex4):
    m = _pos_embed(ex4, 49, 32)
    _randomize_table(m, 49, 32)
    m.eval()
    x = torch.randn(2, 49, 32)
    with torch.no_grad():
        out = _tensor(m(x), "PositionalEmbedding.forward")
    assert not torch.allclose(out, x, atol=1e-7), (
        "forward returned its input unchanged even after we filled the position table with "
        "non-zero values, so the table is never used. Without it, self-attention is a set "
        "operation - the model literally cannot tell the top-left patch from the bottom-right."
    )


def test_PositionalEmbedding_adds_the_same_vector_per_position(ex4):
    m = _pos_embed(ex4, 49, 32)
    _randomize_table(m, 49, 32)
    m.eval()
    x = torch.randn(4, 49, 32)
    with torch.no_grad():
        delta = _tensor(m(x), "PositionalEmbedding.forward") - x
    for b in range(1, 4):
        assert torch.allclose(delta[0], delta[b], atol=1e-5), (
            "What PositionalEmbedding adds depends on the image content: image 0 and image "
            f"{b} got different position terms. It must add the SAME table to every element of "
            "the batch (broadcast over the batch axis) - anything content-dependent is not a "
            "position embedding. Multiplying by the table instead of adding shows up here too."
        )
    assert not torch.allclose(delta[0, 0], delta[0, 1], atol=1e-6), (
        "Every position got the same vector added, so positions are still indistinguishable. "
        "The table needs one independent row per token, indexed by position."
    )


def test_PositionalEmbedding_does_not_modify_its_input(ex4):
    m = _pos_embed(ex4, 49, 32)
    _randomize_table(m, 49, 32)
    m.eval()
    x = torch.randn(2, 49, 32)
    before = x.clone()
    with torch.no_grad():
        m(x)
    assert torch.equal(x, before), (
        "forward mutated the tensor it was given. `x += self.pos` edits the caller's tensor "
        "in place (and would break autograd on a tensor that requires grad); build a new "
        "tensor with `x + ...` instead."
    )


def test_PositionalEmbedding_gradients_flow(ex4):
    m = _pos_embed(ex4, 49, 32)
    if not any(p.requires_grad for p in m.parameters()):
        pytest.fail(
            "PositionalEmbedding has no learnable parameter, so nothing about position can be "
            "learned. ViT's position embeddings are trained jointly with the model."
        )
    assert _grad_reaches_params(m, torch.randn(2, 49, 32)), (
        "No gradient reached the position table. It must be an nn.Parameter that takes part in "
        "forward - a tensor created with torch.randn in __init__ is neither registered nor "
        "trained."
    )


# --------------------------------------------------------------------------------------
# FeedForward (the ablation's baseline)
# --------------------------------------------------------------------------------------

def _ffn(ex4, d_model=16, d_ff=32, dropout=0.0):
    cls_ = ex4.cls("FeedForward")
    return _make(cls_, {"d_model": d_model, "d_ff": d_ff, "dropout": dropout},
                 ["d_model", "d_ff", "dropout"])


def test_FeedForward_preserves_d_model(ex4):
    m = _ffn(ex4)
    m.eval()
    x = torch.randn(2, 7, 16)
    with torch.no_grad():
        out = _tensor(m(x), "FeedForward.forward")
    assert tuple(out.shape) == (2, 7, 16), (
        f"FeedForward(d_model=16, d_ff=32) turned (2, 7, 16) into {tuple(out.shape)}. The FFN "
        "widens to d_ff and projects back, so it is shape-preserving - it sits inside a "
        "residual branch that requires exactly that."
    )


def test_FeedForward_works_on_any_leading_dims(ex4):
    m = _ffn(ex4)
    m.eval()
    with torch.no_grad():
        a = _tensor(m(torch.randn(5, 16)), "FeedForward.forward")
        b = _tensor(m(torch.randn(2, 3, 4, 16)), "FeedForward.forward")
    assert tuple(a.shape) == (5, 16) and tuple(b.shape) == (2, 3, 4, 16), (
        "FeedForward is position-wise: it acts on the last axis and leaves every leading axis "
        "alone. Reshaping to a fixed (B, N, D) inside forward breaks that."
    )


def test_FeedForward_has_two_projections(ex4):
    d_model, d_ff = 16, 32
    m = _ffn(ex4, d_model, d_ff)
    shapes = _linear_shapes(m)
    if shapes:
        assert (d_model, d_ff) in shapes and (d_ff, d_model) in shapes, (
            f"FeedForward's Linear layers are {shapes}; the docstring specifies "
            f"Linear({d_model}->{d_ff}) then Linear({d_ff}->{d_model}). Check the argument "
            "order of nn.Linear(in_features, out_features)."
        )
    else:
        assert _weight_numel(m) >= 2 * d_model * d_ff, (
            f"FeedForward holds {_weight_numel(m)} projection weights; the documented "
            f"d_model->d_ff->d_model MLP needs at least {2 * d_model * d_ff}."
        )
    assert _weight_numel(m) < 2.5 * d_model * d_ff, (
        f"FeedForward holds {_weight_numel(m)} projection weights, about "
        f"{_weight_numel(m) / (d_model * d_ff):.1f}x d_model*d_ff. The BASELINE has exactly two "
        "projections (that is the whole point of the ablation: three projections means you have "
        "already built a gated MLP, and the comparison against GLU measures nothing)."
    )


def test_FeedForward_has_a_nonlinearity(ex4):
    m = _ffn(ex4)
    assert not _is_affine(m, torch.randn(2, 7, 16)), (
        "FeedForward behaves like an affine map, so the activation between the two Linears is "
        "missing (or is applied after the second one and cancels out). Two stacked Linears with "
        "no nonlinearity collapse into a single Linear - the FFN's capacity comes from the GELU "
        "in between."
    )


def test_FeedForward_dropout_is_train_only(ex4):
    m = _ffn(ex4, dropout=0.9)
    x = torch.randn(4, 7, 16)
    m.train()
    a, b = _tensor(m(x), "FeedForward.forward"), _tensor(m(x), "FeedForward.forward")
    assert not torch.allclose(a, b), (
        "With dropout=0.9 two training-mode passes over the same input were identical, so the "
        "dropout argument is unused. The signature takes it, and the docstring places it after "
        "the activation and after the output projection."
    )
    m.eval()
    with torch.no_grad():
        c, d = _tensor(m(x), "FeedForward.forward"), _tensor(m(x), "FeedForward.forward")
    assert torch.allclose(c, d), (
        "Dropout is still random in eval() mode, so your test accuracy is noise. Use "
        "nn.Dropout (it reads self.training itself) or pass training=self.training to "
        "F.dropout."
    )


def test_FeedForward_gradients_flow(ex4):
    m = _ffn(ex4)
    assert _grad_reaches_params(m, torch.randn(2, 7, 16)), (
        "No gradient reached FeedForward's weights - the Linears must be submodules assigned "
        "on self and actually used in forward."
    )


def test_FeedForward_does_not_modify_its_input(ex4):
    m = _ffn(ex4)
    m.eval()
    x = torch.randn(2, 7, 16)
    before = x.clone()
    with torch.no_grad():
        m(x)
    assert torch.equal(x, before), (
        "FeedForward mutated its input. It lives inside a residual branch (x = x + mlp(ln(x))), "
        "so the untouched x is still needed after the call - avoid in-place ops on the argument."
    )


# --------------------------------------------------------------------------------------
# GLUFeedForward
# --------------------------------------------------------------------------------------

GLU_D_MODEL, GLU_D_FF = 16, 24


def _glu_working(ex4, dropout=0.0, x=None):
    """Every variant string your GLUFeedForward accepts, with identically seeded weights."""
    cls_ = ex4.cls("GLUFeedForward")
    x = torch.randn(2, 5, GLU_D_MODEL) if x is None else x

    def build(name):
        return _make(
            cls_,
            {"d_model": GLU_D_MODEL, "d_ff_gated": GLU_D_FF, "dropout": dropout, "variant": name},
            ["d_model", "d_ff_gated", "dropout", "variant"],
        )

    def run(mod):
        mod.eval()
        with torch.no_grad():
            out = mod(x)
        if not isinstance(out, torch.Tensor):
            raise TypeError(f"forward returned {type(out).__name__}, not a Tensor")
        return out

    working, n_todo, errors = _probe(_variant_candidates(ex4), build, run)
    if not working:
        if n_todo and not errors:
            pytest.skip("TODO: GLUFeedForward still raises NotImplementedError for every variant")
        pytest.fail(
            "None of the variant names tried built a working GLUFeedForward.\n"
            f"tried: {_variant_candidates(ex4)[:12]} ...\n"
            f"errors: {dict(list(errors.items())[:4])}\n"
            "The tests read the variant names out of your own notebook (string literals and the "
            "`runs` list), so write the names you support somewhere in the code - and raise "
            "ValueError, not NotImplementedError, for an unknown one (the harness reads "
            "NotImplementedError as 'not written yet')."
        )
    return working, x


def test_GLUFeedForward_preserves_d_model(ex4):
    working, x = _glu_working(ex4)
    for name, _, out in working:
        assert tuple(out.shape) == tuple(x.shape), (
            f"variant {name!r} turned {tuple(x.shape)} into {tuple(out.shape)}. Every MLP "
            "variant has to be a drop-in replacement for the baseline FFN: gate and value "
            "projections go up to d_ff_gated, but the final projection comes back to d_model."
        )


def test_GLUFeedForward_supports_at_least_two_variants(ex4):
    working, _ = _glu_working(ex4)
    names = [n for n, _, _ in working]
    pair = _distinct_pair(working)
    assert pair is not None, (
        f"Only one distinct MLP came out of the variant names that worked ({names[:8]}): with "
        "identical seeds every variant produced bit-identical outputs, so `variant` is being "
        "ignored (or every name falls through to the same branch).\n"
        "The exercise asks for at least two GLU variants - they must differ in the activation "
        "applied to the gate, so they cannot compute the same function."
    )


def test_GLUFeedForward_is_gated(ex4):
    """A gated MLP needs a third projection: value, gate, and the way back down."""
    working, _ = _glu_working(ex4)
    counts = {n: _weight_numel(m) for n, m, _ in working}
    floor = 2.5 * GLU_D_MODEL * GLU_D_FF
    gated = [n for n, c in counts.items() if c >= floor]
    assert gated, (
        f"No variant has enough projection weight to be gated. With d_model={GLU_D_MODEL} and "
        f"d_ff_gated={GLU_D_FF}: a plain FFN needs 2*d_model*d_ff_gated = "
        f"{2 * GLU_D_MODEL * GLU_D_FF} weights, a GLU needs three projections = "
        f"{3 * GLU_D_MODEL * GLU_D_FF}.\nMeasured: {counts}.\n"
        "A GLU computes two separate projections of x, applies the activation to one of them "
        "and multiplies elementwise - one Linear cannot do that."
    )
    for name, count in counts.items():
        if "glu" in name.lower():
            assert count >= floor, (
                f"variant {name!r} has only {count} projection weights (a plain two-Linear FFN "
                f"has {2 * GLU_D_MODEL * GLU_D_FF}), so nothing is being gated even though the "
                "name says GLU."
            )


def test_GLUFeedForward_is_nonlinear(ex4):
    working, x = _glu_working(ex4)
    cls_ = ex4.cls("GLUFeedForward")
    for name, _, _ in working:
        torch.manual_seed(1234)
        m = _make(cls_, {"d_model": GLU_D_MODEL, "d_ff_gated": GLU_D_FF, "dropout": 0.0,
                         "variant": name},
                  ["d_model", "d_ff_gated", "dropout", "variant"])
        assert not _is_affine(m, x), (
            f"variant {name!r} behaves like an affine map. Even the 'bilinear' GLU is quadratic "
            "in x because of the elementwise product of the two branches - an affine result "
            "means the gate is never multiplied in (or the activation was dropped)."
        )


def test_GLUFeedForward_gradients_flow(ex4):
    working, x = _glu_working(ex4)
    cls_ = ex4.cls("GLUFeedForward")
    for name, _, _ in working:
        torch.manual_seed(1234)
        m = _make(cls_, {"d_model": GLU_D_MODEL, "d_ff_gated": GLU_D_FF, "dropout": 0.0,
                         "variant": name},
                  ["d_model", "d_ff_gated", "dropout", "variant"])
        assert _grad_reaches_params(m, x), (
            f"No gradient reached the parameters of variant {name!r}. Both branches must be "
            "registered submodules used inside forward."
        )
        out = _tensor(m(x), "GLUFeedForward.forward")
        assert torch.isfinite(out).all(), (
            f"variant {name!r} produced non-finite values on ordinary N(0,1) input."
        )


def test_GLUFeedForward_dropout_is_train_only(ex4):
    working, x = _glu_working(ex4, dropout=0.9)
    for name, m, _ in working:
        m.train()
        a, b = _tensor(m(x), "GLUFeedForward.forward"), _tensor(m(x), "GLUFeedForward.forward")
        assert not torch.allclose(a, b), (
            f"variant {name!r} ignores the dropout argument: two training-mode passes with "
            "dropout=0.9 were identical. Keep the regularisation identical to the baseline, "
            "otherwise the ablation compares dropout instead of gating."
        )
        m.eval()
        with torch.no_grad():
            c, d = _tensor(m(x), "GLUFeedForward.forward"), _tensor(m(x), "GLUFeedForward.forward")
        assert torch.allclose(c, d), (
            f"variant {name!r} still drops units in eval() mode - test accuracy would be noise."
        )


def test_GLUFeedForward_does_not_modify_its_input(ex4):
    working, x = _glu_working(ex4)
    before = x.clone()
    for name, m, _ in working:
        m.eval()
        with torch.no_grad():
            m(x)
        assert torch.equal(x, before), (
            f"variant {name!r} mutated its input in place; the residual branch still needs the "
            "original x afterwards."
        )


# --------------------------------------------------------------------------------------
# TransformerEncoderBlock
# --------------------------------------------------------------------------------------

class _ProbeMLP(nn.Module):
    """Stand-in MLP, so we can see whether the block really uses the module it was given."""

    def __init__(self, d_model: int):
        super().__init__()
        self.proj = nn.Linear(d_model, d_model)
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        return self.proj(x)


class _ZeroMLP(nn.Module):
    """An MLP branch that contributes exactly nothing, to isolate the residual."""

    def forward(self, x):
        return torch.zeros_like(x)


def _block(ex4, d_model=32, n_heads=4, dropout=0.0, mlp=None):
    cls_ = ex4.cls("TransformerEncoderBlock")
    mlp = _ProbeMLP(d_model) if mlp is None else mlp
    return _make(cls_, {"d_model": d_model, "n_heads": n_heads, "mlp": mlp, "dropout": dropout},
                 ["d_model", "n_heads", "mlp", "dropout"])


def test_TransformerEncoderBlock_preserves_shape(ex4):
    blk = _block(ex4)
    blk.eval()
    x = torch.randn(3, 7, 32)  # B != N on purpose
    with torch.no_grad():
        out = _tensor(blk(x), "TransformerEncoderBlock.forward")
    assert tuple(out.shape) == (3, 7, 32), (
        f"The block turned (B=3, N=7, d_model=32) into {tuple(out.shape)}. An encoder block is "
        "shape-preserving so blocks can be stacked."
    )


def test_TransformerEncoderBlock_keeps_batch_items_independent(ex4):
    """The batch_first trap: (B, N, D) fed to nn.MultiheadAttention's default (N, B, D)."""
    blk = _block(ex4)
    blk.eval()
    x = torch.randn(4, 7, 32)
    with torch.no_grad():
        full = _tensor(blk(x), "TransformerEncoderBlock.forward")
        alone = _tensor(blk(x[:1]), "TransformerEncoderBlock.forward")
    assert torch.allclose(full[0], alone[0], atol=1e-5), (
        "Image 0's output changed when other images shared the batch, so attention is mixing "
        "across the BATCH axis instead of across tokens.\n"
        "nn.MultiheadAttention defaults to batch_first=False, i.e. it reads (seq, batch, embed). "
        "Feeding it (B, N, D) silently treats your batch as the sequence: the shapes still line "
        "up, the model still trains, and every image attends to its neighbours in the batch. "
        "Either construct it with batch_first=True or transpose before and after."
    )


def test_TransformerEncoderBlock_attention_mixes_tokens(ex4):
    blk = _block(ex4)
    blk.eval()
    x = torch.randn(2, 7, 32)
    y = x.clone()
    # a whole new token 0 (a constant offset would be normalised away by the LayerNorm)
    y[:, 0] = torch.randn(2, 32) * 3.0
    with torch.no_grad():
        a = _tensor(blk(x), "TransformerEncoderBlock.forward")
        b = _tensor(blk(y), "TransformerEncoderBlock.forward")
    assert not torch.allclose(a[:, 3], b[:, 3], atol=1e-6), (
        "Changing token 0 left token 3's output untouched, so no information travels between "
        "tokens. Self-attention is the only place in the block where tokens talk to each other "
        "(LayerNorm and the MLP are position-wise); check that you pass x as query, key AND "
        "value."
    )


def test_TransformerEncoderBlock_is_permutation_equivariant(ex4):
    blk = _block(ex4)
    blk.eval()
    x = torch.randn(2, 7, 32)
    perm = torch.randperm(7)
    with torch.no_grad():
        a = _tensor(blk(x), "TransformerEncoderBlock.forward")[:, perm]
        b = _tensor(blk(x[:, perm]), "TransformerEncoderBlock.forward")
    assert torch.allclose(a, b, atol=1e-4), (
        "Shuffling the tokens changed more than the order of the outputs. A block with no mask "
        "and no positional term must be permutation-equivariant: block(x)[perm] == "
        "block(x[perm]). Position information belongs in PositionalEmbedding, before the "
        "blocks - not inside them."
    )


def test_TransformerEncoderBlock_has_residual_connections(ex4):
    """Zero every weight in the block and hand it an MLP that returns 0: only x can survive."""
    blk = _block(ex4, mlp=_ZeroMLP())
    with torch.no_grad():
        for p in blk.parameters():
            p.zero_()
    blk.eval()
    x = torch.randn(2, 7, 32)
    with torch.no_grad():
        out = _tensor(blk(x), "TransformerEncoderBlock.forward")
    assert torch.allclose(out, x, atol=1e-5), (
        "With both sub-layers forced to output zero the block should return x unchanged, but it "
        f"returned something else (max |out - x| = {(out - x).abs().max().item():.4f}).\n"
        "The documented pre-LN block is  x = x + Drop(Attn(LN(x)))  then  x = x + Drop(MLP(LN(x))): "
        "the skip connection adds to x, and the LayerNorm sits INSIDE the branch, never on the "
        "result. Overwriting x with the sub-layer output (x = attn(ln(x))) removes the gradient "
        "highway that makes deep stacks trainable."
    )


def test_TransformerEncoderBlock_uses_the_mlp_it_was_given(ex4):
    probe = _ProbeMLP(32)
    blk = _block(ex4, mlp=probe)
    blk.eval()
    x = torch.randn(2, 7, 32)
    out = _tensor(blk(x), "TransformerEncoderBlock.forward")
    assert probe.calls > 0, (
        "The block never called the `mlp` module it was constructed with. That argument is the "
        "whole experiment: TinyViT swaps a FeedForward for a GLUFeedForward there, so a block "
        "that builds its own FFN internally makes the ablation impossible."
    )
    out.sum().backward()
    assert probe.proj.weight.grad is not None and probe.proj.weight.grad.abs().sum() > 0, (
        "The given mlp ran but no gradient reached it. Store it as a submodule "
        "(self.mlp = mlp) so it is registered, and use its output on the residual path."
    )


def test_TransformerEncoderBlock_uses_attention(ex4):
    blk = _block(ex4, n_heads=4)
    mhas = [m for m in blk.modules() if isinstance(m, nn.MultiheadAttention)]
    src = ex4.src("TransformerEncoderBlock").lower()
    hand_rolled = "scaled_dot_product_attention" in src or "softmax" in src
    assert mhas or hand_rolled, (
        "No attention found in the block: neither an nn.MultiheadAttention submodule nor a "
        "hand-written softmax attention. The exercise asks for nn.MultiheadAttention."
    )
    for mha in mhas:
        assert mha.num_heads == 4, (
            f"The block was built with n_heads=4 but its attention has num_heads="
            f"{mha.num_heads}. Pass n_heads through; d_model must also be divisible by it, "
            "since the heads split the model width between them."
        )


def test_TransformerEncoderBlock_gradients_flow(ex4):
    blk = _block(ex4)
    x = torch.randn(2, 7, 32, requires_grad=True)
    out = _tensor(blk(x), "TransformerEncoderBlock.forward")
    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0, (
        "No finite, non-zero gradient reached the block's input; the stack above it can never "
        "learn. Something on the path is detached, wrapped in no_grad, or not a tensor op."
    )


def test_TransformerEncoderBlock_is_deterministic_in_eval(ex4):
    blk = _block(ex4, dropout=0.5)
    blk.eval()
    x = torch.randn(2, 7, 32)
    with torch.no_grad():
        a = _tensor(blk(x), "TransformerEncoderBlock.forward")
        b = _tensor(blk(x), "TransformerEncoderBlock.forward")
    assert torch.allclose(a, b), (
        "Two eval() passes over the same input disagreed, so dropout is still active at "
        "evaluation time (F.dropout without training=self.training, or a functional dropout on "
        "the residual). Every accuracy number you report would be noisy."
    )


# --------------------------------------------------------------------------------------
# TinyViT
# --------------------------------------------------------------------------------------

VIT_KW = dict(patch_size=4, d_model=32, n_heads=4, n_layers=1, d_ff=64, dropout=0.0)
VIT_ORDER = ["patch_size", "d_model", "n_heads", "n_layers", "d_ff", "dropout", "mlp_kind"]


def _vit_working(ex4, **overrides):
    """Every mlp_kind string TinyViT accepts, each built from the same seed."""
    cls_ = ex4.cls("TinyViT")
    kw = dict(VIT_KW)
    kw.update(overrides)
    x = _img(2, seed=3)

    def build(kind):
        return _make(cls_, dict(kw, mlp_kind=kind), VIT_ORDER)

    def run(model):
        model.eval()
        with torch.no_grad():
            out = model(x)
        if not isinstance(out, torch.Tensor):
            raise TypeError(f"forward returned {type(out).__name__}, not a Tensor")
        return out

    working, n_todo, errors = _probe(_kind_candidates(ex4), build, run)
    if not working:
        if n_todo and not errors:
            pytest.skip("TODO: TinyViT still raises NotImplementedError for every mlp_kind")
        pytest.fail(
            "TinyViT could not be built (and run) with any of the mlp_kind names tried.\n"
            f"tried: {_kind_candidates(ex4)[:12]} ...\n"
            f"errors: {dict(list(errors.items())[:4])}\n"
            "The tests read your names from the notebook - the easiest fix is to fill in the "
            "`runs = [...]` list in the experiment cell with the kinds you support (you need it "
            "for the ablation anyway)."
        )
    return working, x


def _one_vit(ex4, **overrides):
    working, x = _vit_working(ex4, **overrides)
    kind, model, out = working[0]
    return kind, model, out, x


def test_TinyViT_outputs_class_logits(ex4):
    kind, model, out, x = _one_vit(ex4)
    assert tuple(out.shape) == (2, N_CLASSES), (
        f"TinyViT(mlp_kind={kind!r}) mapped (2, 1, 28, 28) to {tuple(out.shape)}; expected "
        f"(2, {N_CLASSES}) - one raw logit per MNIST class. The token axis has to be pooled "
        "away (mean over tokens, or a CLS token) before the classification head."
    )
    assert torch.isfinite(out).all(), (
        "TinyViT produced NaN/Inf on ordinary random input - check for a division by a zero "
        "std, or a softmax over an axis of size 0."
    )


def test_TinyViT_rejects_a_patch_size_that_does_not_divide_28(ex4):
    cls_ = ex4.cls("TinyViT")
    with pytest.raises((AssertionError, ValueError)):
        _make(cls_, dict(VIT_KW, patch_size=5, mlp_kind="ffn"), VIT_ORDER)


def test_TinyViT_works_for_another_patch_size(ex4):
    kind, model, out, x = _one_vit(ex4, patch_size=7)
    assert tuple(out.shape) == (2, N_CLASSES), (
        f"With patch_size=7 (a 4x4 grid = 16 tokens) TinyViT returned {tuple(out.shape)}. "
        "num_tokens, the position table and the patch dimension all follow from patch_size - "
        "nothing may be hard-coded to 49 or 16."
    )


def test_TinyViT_keeps_batch_items_independent(ex4):
    kind, model, out, x = _one_vit(ex4)
    x4 = _img(4, seed=5)
    model.eval()
    with torch.no_grad():
        full = _tensor(model(x4), "TinyViT.forward")
        alone = _tensor(model(x4[:1]), "TinyViT.forward")
    assert torch.allclose(full[0], alone[0], atol=1e-4), (
        "The logits for image 0 depend on which other images share the batch. Two usual "
        "causes: nn.MultiheadAttention left at batch_first=False (your batch is being read as "
        "the sequence), or a pooling/normalisation taken over the batch axis instead of the "
        "token axis. At test time this makes the prediction depend on batch order."
    )


def test_TinyViT_is_deterministic_in_eval(ex4):
    kind, model, out, x = _one_vit(ex4, dropout=0.5)
    model.eval()
    with torch.no_grad():
        a = _tensor(model(x), "TinyViT.forward")
        b = _tensor(model(x), "TinyViT.forward")
    assert torch.allclose(a, b), (
        "Two eval() passes over the same images gave different logits, so dropout is still on "
        "during evaluation. Call model.eval() before measuring - and make sure every dropout "
        "you wrote respects self.training."
    )


def test_TinyViT_logits_depend_on_the_image(ex4):
    kind, model, out, x = _one_vit(ex4)
    model.eval()
    with torch.no_grad():
        a = _tensor(model(_img(2, seed=11)), "TinyViT.forward")
        b = _tensor(model(_img(2, seed=12)), "TinyViT.forward")
    assert not torch.allclose(a, b, atol=1e-6), (
        "Two completely different batches produced the same logits, so the image never reaches "
        "the head - the forward is probably returning the head applied to a constant (or the "
        "pooling collapsed everything)."
    )


def test_TinyViT_gradients_reach_the_patch_embedding(ex4):
    kind, model, out, x = _one_vit(ex4, n_layers=2)
    img = _img(2, seed=7).requires_grad_(True)
    model.train()
    logits = _tensor(model(img), "TinyViT.forward")
    logits.sum().backward()
    assert img.grad is not None and torch.isfinite(img.grad).all() and img.grad.abs().sum() > 0, (
        "No gradient reached the input image, so the patch embedding at the very bottom of the "
        "model can never be trained. Something between the image and the logits leaves the "
        "autograd graph - patchify built from .numpy()/torch.tensor(...), a .detach(), or a "
        "torch.no_grad() block."
    )
    early = [(n, p) for n, p in model.named_parameters()
             if p.requires_grad and ("patch" in n.lower() or "embed" in n.lower())]
    for n, p in early:
        assert p.grad is not None and p.grad.abs().sum() > 0, (
            f"Parameter {n!r} got no gradient although it sits on the path from the image to "
            "the logits. Check that it is used in forward (an unused module still shows up in "
            "the parameter count and silently inflates it)."
        )


def test_TinyViT_mlp_kind_selects_the_mlp(ex4):
    working, _ = _vit_working(ex4)
    names = [n for n, _, _ in working]
    pair = _distinct_pair(working, atol=1e-6)
    assert pair is not None, (
        f"Every mlp_kind that built ({names[:8]}) produced the same model from the same seed, "
        "so mlp_kind is not selecting anything. The ablation needs the baseline FeedForward and "
        "your GLU variants to be genuinely different blocks - otherwise all three runs in your "
        "report are the same experiment."
    )


def test_TinyViT_blocks_share_no_weights_across_layers(ex4):
    kind, model, out, x = _one_vit(ex4, n_layers=2)
    ids = [id(p) for p in model.parameters()]
    assert len(ids) == len(set(ids)), (
        "Two layers of the stack point at the same parameter tensors. Building ONE mlp/block "
        "and putting the same object into the ModuleList n_layers times ties the layers "
        "together - each block needs its own freshly constructed mlp."
    )


# --------------------------------------------------------------------------------------
# train_one_run
# --------------------------------------------------------------------------------------

class _TinyClassifier(nn.Module):
    """A throwaway model, so train_one_run can be checked before TinyViT is finished."""

    def __init__(self, n_classes: int = N_CLASSES):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(MNIST_SIDE * MNIST_SIDE, n_classes))

    def forward(self, x):
        return self.net(x)


def _fake_loader(n_batches=2, batch=4, seed=0):
    """A list of (images, labels) - all train_one_run ever does with a loader is iterate it."""
    g = torch.Generator().manual_seed(seed)
    return [
        (torch.randn(batch, 1, MNIST_SIDE, MNIST_SIDE, generator=g),
         torch.randint(0, N_CLASSES, (batch,), generator=g))
        for _ in range(n_batches)
    ]


def _cfg(ex4, **overrides):
    TrainConfig = ex4.raw("TrainConfig")
    kw = dict(seed=0, batch_size=4, epochs=1, lr=1e-3, weight_decay=0.01, device="cpu")
    kw.update(overrides)
    if TrainConfig is None:
        import types
        return types.SimpleNamespace(**kw)
    return TrainConfig(**kw)


def _run(ex4, model=None, **cfg_kw):
    fn = ex4.fn("train_one_run")
    model = _TinyClassifier() if model is None else model
    return fn("selfcheck", model, _fake_loader(2), _fake_loader(1, seed=1), _cfg(ex4, **cfg_kw)), model


def test_train_one_run_returns_a_metrics_dict(ex4):
    out, _ = _run(ex4)
    assert isinstance(out, dict), (
        f"train_one_run returned {type(out).__name__}; the signature promises a dict of "
        "metrics. You choose the keys - but the caller collects the returned objects into "
        "`results`, so everything your report needs has to come back from here."
    )
    assert out, (
        "train_one_run returned an empty dict. Fill it with the numbers that back your claim: "
        "the loss curve, per-epoch test accuracy, the best accuracy, the trainable parameter "
        "count - whatever your write-up compares across the variants."
    )
    assert all(isinstance(k, str) for k in out), "Use string keys so the dict is readable."


def test_train_one_run_metrics_are_numbers(ex4):
    out, _ = _run(ex4)

    def numeric(v):
        if isinstance(v, bool):
            return False
        if isinstance(v, (int, float)):
            return True
        if isinstance(v, torch.Tensor):
            return v.numel() > 0
        if isinstance(v, (list, tuple)):
            return len(v) > 0 and all(numeric(e) for e in v)
        if isinstance(v, dict):
            return len(v) > 0 and all(numeric(e) for e in v.values())
        return False

    assert any(numeric(v) for v in out.values()), (
        f"None of the returned values is a number or a sequence of numbers (got "
        f"{ {k: type(v).__name__ for k, v in out.items()} }). Metrics you cannot plot or "
        "compare will not support a conclusion - and detach any tensor you keep (loss.item()) "
        "so the graph is not held alive for the whole run."
    )


def test_train_one_run_actually_optimizes(ex4):
    model = _TinyClassifier()
    before = [p.detach().clone() for p in model.parameters()]
    _run(ex4, model=model)
    after = list(model.parameters())
    assert any(not torch.equal(a, b) for a, b in zip(before, after)), (
        "The model's parameters are unchanged after a full epoch, so no optimisation happened. "
        "The four steps have to appear in this order and all four have to be there: compute the "
        "loss, zero_grad(), loss.backward(), opt.step()."
    )
    assert all(torch.isfinite(p).all() for p in after), (
        "Some parameters became NaN/Inf after one epoch - the loss is diverging or is not the "
        "loss you meant."
    )


def test_train_one_run_uses_a_classification_loss(ex4):
    ex4.fn("train_one_run")  # skip while it is still a TODO
    text = _notebook_code(ex4).lower()
    tokens = ("cross_entropy", "crossentropyloss", "nll_loss", "nllloss", "log_softmax",
              "logsoftmax")
    assert any(t in text for t in tokens), (
        "No classification loss found anywhere in the notebook. The model returns RAW logits of "
        "shape (B, 10) and the labels are integer class indices of shape (B,) - which single "
        "torch loss consumes exactly that pair (and does the log-softmax internally, so you "
        "must NOT softmax first)? An MSE against one-hot targets is the classic wrong turn "
        "here."
    )


def test_train_one_run_runs_multiple_epochs(ex4):
    out, _ = _run(ex4, epochs=2)
    assert isinstance(out, dict) and out, (
        "train_one_run did not survive cfg.epochs=2 with a two-batch loader. The loop must read "
        "its length from cfg, and the metrics you accumulate must keep working across epochs."
    )
