"""Self-checks for ex1: einsum warmup + attention fundamentals (notebook cells 42-52).

    PASSED   your implementation matches the documented contract
    FAILED   you wrote something, but it does not match -- read the message
    SKIPPED  still a TODO

Conventions this file enforces (they come straight from the notebook):
    * the four ``einsum_*`` functions must be written with ``torch.einsum``
    * ``mask == True`` means INVALID / masked out (probability 0)
    * ``make_causal_mask`` is True strictly ABOVE the diagonal (the diagonal
      itself is False = "a token may attend to itself")
"""

from __future__ import annotations

import ast
import math

import pytest
import torch

# ---------------------------------------------------------------------------
# Shapes. Everything is deliberately NON-SQUARE so that a contraction over the
# wrong axis cannot accidentally produce the right shape.
# ---------------------------------------------------------------------------
B, T, D, H = 2, 3, 5, 7          # linear projection:  x (B,T,D) @ W (D,H)
AB, AH, AT, ADH = 2, 3, 4, 5     # attention:          q/k/v (B,H,T,Dh)

_FORBIDDEN_CALLS = {"matmul", "mm", "bmm", "dot", "tensordot", "inner"}


def _ast_summary(src: str) -> tuple[set[str], bool]:
    """(names of functions/methods called, whether the ``@`` operator is used).

    Parsed from the AST rather than grepped from the text so that a comment
    such as ``# same as x @ W`` never makes a test lie.
    """
    called: set[str] = set()
    matmul_operator = False
    try:
        tree = ast.parse(src)
    except SyntaxError:  # pragma: no cover - the notebook already ran it
        return called, matmul_operator
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute):
                called.add(func.attr)
            elif isinstance(func, ast.Name):
                called.add(func.id)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
            matmul_operator = True
    return called, matmul_operator


def _assert_einsum_only(src: str, name: str) -> None:
    called, matmul_operator = _ast_summary(src)
    assert "einsum" in called, (
        f"{name} must be expressed with torch.einsum -- the notebook says so explicitly "
        f"('you are required to use torch.einsum not matmul (we check)'). Write the shapes "
        f"down with named axes first, decide which letter is summed over, then put the "
        f"letters you want to keep after '->'."
    )
    bad = sorted(_FORBIDDEN_CALLS & called)
    assert not bad and not matmul_operator, (
        f"{name} still uses {'the @ operator' if matmul_operator else 'torch.' + bad[0]}. "
        f"The point of this section is to say the same contraction in einsum notation: "
        f"repeated letters are summed over, letters after '->' are kept."
    )


# The oracles below are written as slow, explicit Python loops on purpose: they state the
# DEFINITION of each operation, so they can check your work without being a usable answer.
def _slices(x: torch.Tensor, dim: int):
    """(x rearranged so `dim` is last and flattened to rows, the rearranged shape)."""
    moved = x.movedim(dim, -1)
    return moved.reshape(-1, moved.shape[-1]), moved.shape


def _softmax_reference(x: torch.Tensor, dim: int) -> torch.Tensor:
    """exp(v - max) / sum(exp(v - max)), one slice at a time, in plain Python floats."""
    rows, shape = _slices(x.double(), dim)
    out = torch.empty_like(rows)
    for r in range(rows.shape[0]):
        vals = [float(v) for v in rows[r]]
        top = max(vals)
        e = [math.exp(v - top) for v in vals]
        tot = sum(e)
        out[r] = torch.tensor([v / tot for v in e], dtype=torch.float64)
    return out.reshape(shape).movedim(-1, dim).to(x.dtype)


def _masked_softmax_reference(x: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
    """Softmax of the mask==False entries only; an entirely masked slice becomes all zeros."""
    rows, shape = _slices(x.double(), dim)
    mrows, _ = _slices(torch.broadcast_to(mask, x.shape), dim)
    out = torch.zeros_like(rows)
    for r in range(rows.shape[0]):
        keep = [c for c in range(rows.shape[1]) if not bool(mrows[r, c])]
        if not keep:
            continue  # nothing valid in this slice -> stays all zeros
        vals = [float(rows[r, c]) for c in keep]
        top = max(vals)
        e = [math.exp(v - top) for v in vals]
        tot = sum(e)
        for c, ev in zip(keep, e):
            out[r, c] = ev / tot
    return out.reshape(shape).movedim(-1, dim).to(x.dtype)


def _causal_reference(t: int) -> torch.Tensor:
    """mask[i, j] is True exactly when key j lies in the future of query i."""
    ref = torch.zeros(t, t, dtype=torch.bool)
    for i in range(t):
        for j in range(t):
            ref[i, j] = j > i
    return ref


# ===========================================================================
# einsum_linear_btd_dh_to_bth :  x (B,T,D) , W (D,H)  ->  y (B,T,H)
# ===========================================================================
def test_einsum_linear_btd_dh_to_bth_shape(ex1):
    fn = ex1.fn("einsum_linear_btd_dh_to_bth")
    x = torch.randn(B, T, D)
    W = torch.randn(D, H)
    out = fn(x, W)
    assert tuple(out.shape) == (B, T, H), (
        f"expected shape (B,T,H)=({B},{T},{H}) but got {tuple(out.shape)}. "
        f"'d' is the axis shared by x and W, so it is the one that gets summed over; "
        f"'b','t','h' are the axes you keep."
    )


def test_einsum_linear_btd_dh_to_bth_values(ex1):
    fn = ex1.fn("einsum_linear_btd_dh_to_bth")
    x = torch.randn(B, T, D, dtype=torch.float64)
    W = torch.randn(D, H, dtype=torch.float64)
    ref = x @ W
    out = fn(x, W)
    assert out.dtype == x.dtype, (
        f"expected dtype {x.dtype} (the dtype of the inputs) but got {out.dtype} -- "
        f"einsum keeps the input dtype, so a cast here means you built a new tensor somewhere."
    )
    assert torch.allclose(out, ref), (
        "values do not match x @ W. Check the order of the output labels: 'btd,dh->bth' "
        "contracts d; writing 'btd,dh->bht' or contracting the wrong letter silently "
        "reorders/mixes your features."
    )


def test_einsum_linear_btd_dh_to_bth_non_contiguous_input(ex1):
    fn = ex1.fn("einsum_linear_btd_dh_to_bth")
    x = torch.randn(B, D, T, dtype=torch.float64).transpose(1, 2)  # (B,T,D), non-contiguous
    W = torch.randn(D, H, dtype=torch.float64)
    assert not x.is_contiguous()
    out = fn(x, W)
    assert torch.allclose(out, x @ W), (
        "wrong result for a non-contiguous input. einsum reads strides, so it handles this "
        "for free -- a mismatch means you reshaped/viewed the data instead of naming its axes."
    )


def test_einsum_linear_btd_dh_to_bth_uses_einsum(ex1):
    ex1.fn("einsum_linear_btd_dh_to_bth")
    _assert_einsum_only(ex1.src("einsum_linear_btd_dh_to_bth"), "einsum_linear_btd_dh_to_bth")


# ===========================================================================
# einsum_pairwise_dot :  x,y (B,T,D)  ->  dots (B,T)
# ===========================================================================
def test_einsum_pairwise_dot_shape(ex1):
    fn = ex1.fn("einsum_pairwise_dot")
    x = torch.randn(B, T, D)
    y = torch.randn(B, T, D)
    out = fn(x, y)
    assert tuple(out.shape) == (B, T), (
        f"expected shape (B,T)=({B},{T}) but got {tuple(out.shape)}. This is a PAIRWISE dot: "
        f"element (b,t) of x is paired with element (b,t) of y, so 'b' and 't' must be the "
        f"SAME letter in both inputs. Giving y its own time letter ('btd,bsd->bts') builds the "
        f"all-pairs score matrix instead."
    )


def test_einsum_pairwise_dot_values(ex1):
    fn = ex1.fn("einsum_pairwise_dot")
    x = torch.randn(B, T, D, dtype=torch.float64)
    y = torch.randn(B, T, D, dtype=torch.float64)
    ref = torch.empty(B, T, dtype=torch.float64)
    for b in range(B):
        for t in range(T):
            ref[b, t] = torch.dot(x[b, t], y[b, t])
    out = fn(x, y)
    assert torch.allclose(out, ref), (
        "dots[b,t] must be the dot product of x[b,t] and y[b,t], i.e. the sum over the feature "
        "axis 'd' only. If you summed over 't' instead you averaged away the sequence."
    )


def test_einsum_pairwise_dot_uses_einsum(ex1):
    ex1.fn("einsum_pairwise_dot")
    _assert_einsum_only(ex1.src("einsum_pairwise_dot"), "einsum_pairwise_dot")


# ===========================================================================
# einsum_qk_scores :  q,k (B,H,T,Dh)  ->  scores (B,H,T,T)
# ===========================================================================
def test_einsum_qk_scores_shape(ex1):
    fn = ex1.fn("einsum_qk_scores")
    q = torch.randn(AB, AH, AT, ADH)
    k = torch.randn(AB, AH, AT, ADH)
    out = fn(q, k)
    assert tuple(out.shape) == (AB, AH, AT, AT), (
        f"expected shape (B,H,T,T)=({AB},{AH},{AT},{AT}) but got {tuple(out.shape)}. "
        f"The head dim 'Dh' is contracted away (same letter in q and k); the two time axes "
        f"must get DIFFERENT letters ('i' for the query position, 'j' for the key position) "
        f"so that both survive into the output."
    )


def test_einsum_qk_scores_values(ex1):
    fn = ex1.fn("einsum_qk_scores")
    q = torch.randn(AB, AH, AT, ADH, dtype=torch.float64)
    k = torch.randn(AB, AH, AT, ADH, dtype=torch.float64)
    ref = torch.empty(AB, AH, AT, AT, dtype=torch.float64)
    for b in range(AB):
        for h in range(AH):
            for i in range(AT):
                for j in range(AT):
                    ref[b, h, i, j] = torch.dot(q[b, h, i], k[b, h, j])
    assert not torch.allclose(ref, ref.transpose(-1, -2))  # guard: the test can see a transpose
    out = fn(q, k)
    assert torch.allclose(out, ref), (
        "scores[b,h,i,j] must be dot(q[b,h,i], k[b,h,j]). If your result equals the TRANSPOSE "
        "of that, you wrote the output labels in the wrong order ('...ji' instead of '...ij') "
        "-- rows are indexed by the query, columns by the key."
    )


def test_einsum_qk_scores_row_is_the_query(ex1):
    """Orientation check: query 0 is the only active one, so only ROW 0 may be non-zero."""
    fn = ex1.fn("einsum_qk_scores")
    q = torch.zeros(AB, AH, AT, ADH)
    q[:, :, 0, :] = 1.0
    k = torch.randn(AB, AH, AT, ADH)
    out = fn(q, k)
    assert torch.allclose(out[:, :, 0, :], k.sum(dim=-1)), (
        "with only query 0 non-zero, scores[b,h,0,j] must be sum_d k[b,h,j,d]. Row i of the "
        "score matrix belongs to query i."
    )
    assert torch.count_nonzero(out[:, :, 1:, :]) == 0, (
        "every row other than row 0 must be zero here, because only query 0 is non-zero. "
        "Non-zeros elsewhere mean your score matrix is transposed: you put the query on the "
        "column axis instead of the row axis."
    )


def test_einsum_qk_scores_uses_einsum(ex1):
    ex1.fn("einsum_qk_scores")
    _assert_einsum_only(ex1.src("einsum_qk_scores"), "einsum_qk_scores")


# ===========================================================================
# einsum_apply_attention :  weights (B,H,T,T) , v (B,H,T,Dh)  ->  out (B,H,T,Dh)
# ===========================================================================
def test_einsum_apply_attention_shape(ex1):
    fn = ex1.fn("einsum_apply_attention")
    w = torch.rand(AB, AH, AT, AT)
    w = w / w.sum(dim=-1, keepdim=True)
    v = torch.randn(AB, AH, AT, ADH)
    out = fn(w, v)
    assert tuple(out.shape) == (AB, AH, AT, ADH), (
        f"expected shape (B,H,T,Dh)=({AB},{AH},{AT},{ADH}) but got {tuple(out.shape)}. "
        f"The KEY axis 'j' of weights is the one shared with v and therefore summed away; "
        f"the query axis 'i' and the feature axis 'd' are kept."
    )


def test_einsum_apply_attention_values(ex1):
    fn = ex1.fn("einsum_apply_attention")
    w = torch.rand(AB, AH, AT, AT, dtype=torch.float64)
    w = w / w.sum(dim=-1, keepdim=True)
    v = torch.randn(AB, AH, AT, ADH, dtype=torch.float64)
    out = fn(w, v)
    assert torch.allclose(out, w @ v), (
        "out[b,h,i] must be sum_j weights[b,h,i,j] * v[b,h,j]. Summing over the query axis "
        "instead of the key axis gives a same-shaped but completely different tensor -- that is "
        "why the shape test alone cannot save you here."
    )


def test_einsum_apply_attention_one_hot_selects_that_value(ex1):
    """If row i of the weights is one-hot on j, output row i must BE value row j."""
    fn = ex1.fn("einsum_apply_attention")
    pick = [2, 0, 3, 1]  # query i attends only to key pick[i]
    w = torch.zeros(AB, AH, AT, AT)
    for i, j in enumerate(pick):
        w[:, :, i, j] = 1.0
    v = torch.randn(AB, AH, AT, ADH)
    out = fn(w, v)
    expected = v[:, :, pick, :]
    assert torch.allclose(out, expected), (
        "a one-hot attention row must copy the value it points at: out[b,h,i] = v[b,h,pick[i]]. "
        "Getting the values permuted the other way round means you contracted the query axis "
        "of the weights instead of the key axis."
    )


def test_einsum_apply_attention_uses_einsum(ex1):
    ex1.fn("einsum_apply_attention")
    _assert_einsum_only(ex1.src("einsum_apply_attention"), "einsum_apply_attention")


# ===========================================================================
# stable_softmax(x, dim=-1)
# ===========================================================================
def test_stable_softmax_matches_reference_last_dim(ex1):
    fn = ex1.fn("stable_softmax")
    x = torch.randn(4, 6, dtype=torch.float64) * 3.0
    out = fn(x)
    assert torch.allclose(out, _softmax_reference(x, dim=-1), atol=1e-10), (
        "values disagree with torch.softmax along the last dim. Subtracting the per-slice max "
        "is mathematically a no-op (softmax is shift invariant), so it must not change the "
        "answer -- if it did, you probably subtracted a GLOBAL max, or forgot keepdim=True and "
        "broadcast the max along the wrong axis."
    )


def test_stable_softmax_default_dim_is_last(ex1):
    fn = ex1.fn("stable_softmax")
    x = torch.randn(4, 6)
    assert torch.allclose(fn(x), fn(x, dim=-1)), (
        "calling stable_softmax(x) without a dim must behave exactly like dim=-1 "
        "(that is the default in the signature) -- do not hard-code a different axis."
    )


def test_stable_softmax_dim_zero(ex1):
    fn = ex1.fn("stable_softmax")
    x = torch.randn(4, 6, dtype=torch.float64) * 3.0
    out = fn(x, dim=0)
    assert torch.allclose(out, _softmax_reference(x, dim=0), atol=1e-10), (
        "dim=0 must normalise down the COLUMNS. If this fails while dim=-1 passes, your max "
        "(or your sum) is hard-coded to the last axis instead of using the `dim` you were given."
    )
    assert torch.allclose(out.sum(dim=0), torch.ones(6, dtype=torch.float64), atol=1e-10), (
        "with dim=0 each column must sum to 1."
    )


def test_stable_softmax_middle_dim(ex1):
    fn = ex1.fn("stable_softmax")
    x = torch.randn(2, 5, 3, dtype=torch.float64)
    out = fn(x, dim=1)
    assert torch.allclose(out, _softmax_reference(x, dim=1), atol=1e-10), (
        "a positive, non-last dim must work too -- reduce with keepdim=True over `dim` so the "
        "broadcast puts the max/sum back on the right axis."
    )
    assert tuple(out.shape) == (2, 5, 3), (
        f"softmax must not change the shape, got {tuple(out.shape)}; a missing keepdim=True "
        f"followed by an unsqueeze in the wrong place is the usual cause."
    )


def test_stable_softmax_sums_to_one(ex1):
    fn = ex1.fn("stable_softmax")
    x = torch.randn(3, 7, dtype=torch.float64) * 5.0
    s = fn(x, dim=-1).sum(dim=-1)
    assert torch.allclose(s, torch.ones(3, dtype=torch.float64), atol=1e-10), (
        f"each row must sum to 1 (these are probabilities), got {s.tolist()}. Dividing by the "
        f"wrong sum -- e.g. the total over the whole tensor -- breaks this."
    )


def test_stable_softmax_no_overflow_large_positive(ex1):
    fn = ex1.fn("stable_softmax")
    x = torch.tensor([[1e30, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 3.0]])
    out = fn(x, dim=-1)
    assert torch.isfinite(out).all(), (
        "nan/inf for a row containing 1e30: exp(1e30) overflows to inf and inf/inf is nan. "
        "This is the whole point of the 'stable' in stable_softmax -- shift each slice by its "
        "own maximum BEFORE exponentiating."
    )
    assert torch.allclose(out.sum(dim=-1), torch.ones(2), atol=1e-6)
    assert out[0, 0] == pytest.approx(1.0, abs=1e-6), (
        "the 1e30 entry dominates its row, so it should receive essentially all of the "
        "probability mass."
    )


def test_stable_softmax_all_entries_huge(ex1):
    fn = ex1.fn("stable_softmax")
    x = torch.full((2, 4), 200.0)   # exp(200) is already inf in float32
    out = fn(x, dim=-1)
    assert torch.isfinite(out).all(), (
        "a row of identical large values must still be finite: exp(200) overflows to inf in "
        "float32 and inf/inf is nan. After shifting the row by its own maximum every entry is "
        "exp(0)=1."
    )
    assert torch.allclose(out, torch.full((2, 4), 0.25), atol=1e-4), (
        f"all entries in the row are equal, so every one deserves the same probability 1/4, got "
        f"{out[0].tolist()}."
    )


def test_stable_softmax_large_negative(ex1):
    fn = ex1.fn("stable_softmax")
    x = torch.tensor([[-1e30, -1e29, -1e28, 0.0], [-200.0, -200.0, -200.0, -200.0]])
    out = fn(x, dim=-1)
    assert torch.isfinite(out).all(), (
        "nan/inf for very negative logits: exp() of them underflows to 0, and 0/0 is nan. "
        "Shifting by the row maximum keeps at least one term equal to exp(0)=1, so the "
        "denominator can never be zero."
    )
    assert torch.allclose(out.sum(dim=-1), torch.ones(2), atol=1e-4), (
        f"each row must still sum to 1, got {out.sum(dim=-1).tolist()}. In the second row every "
        f"logit is equal, so that row is simply uniform."
    )
    assert torch.allclose(out[1], torch.full((4,), 0.25), atol=1e-4), (
        "equal logits, however negative, mean equal probabilities."
    )


def test_stable_softmax_shift_invariance(ex1):
    fn = ex1.fn("stable_softmax")
    x = torch.randn(4, 6, dtype=torch.float64)
    shift = torch.tensor([[0.0], [1000.0], [-1000.0], [500.0]], dtype=torch.float64)
    a = fn(x, dim=-1)
    b = fn(x + shift, dim=-1)
    assert torch.isfinite(b).all(), (
        "adding a per-row constant made the output non-finite: exp(1000) overflows even in "
        "float64. Softmax is shift invariant, so a stable implementation is immune to this."
    )
    assert torch.allclose(a, b, atol=1e-10), (
        "softmax(x + c) must equal softmax(x) for a constant c added to a whole slice -- the "
        "constant cancels between numerator and denominator. A result that changes means the "
        "shift you subtract is not constant along `dim`."
    )


def test_stable_softmax_does_not_modify_input(ex1):
    fn = ex1.fn("stable_softmax")
    x = torch.randn(3, 5)
    snapshot = x.clone()
    fn(x, dim=-1)
    assert torch.equal(x, snapshot), (
        "stable_softmax must not touch its argument, but x changed. `x -= x.max(...)` edits the "
        "caller's tensor in place; build a new tensor (`x - x.max(...)`) instead."
    )


def test_stable_softmax_preserves_shape_and_dtype(ex1):
    fn = ex1.fn("stable_softmax")
    x = torch.randn(2, 3, 4, dtype=torch.float64)
    out = fn(x)
    assert tuple(out.shape) == (2, 3, 4), f"shape must be unchanged, got {tuple(out.shape)}"
    assert out.dtype == torch.float64, (
        f"expected dtype float64 (the dtype you were handed) but got {out.dtype} -- going "
        f"through numpy or through a float32 literal silently downcasts the result."
    )


def test_stable_softmax_gradients_flow(ex1):
    fn = ex1.fn("stable_softmax")
    base = torch.randn(3, 4, requires_grad=True)
    out = fn(base * 1.0)
    assert out.requires_grad, (
        "the output no longer tracks gradients. Stay inside torch ops -- detaching, calling "
        ".item()/.numpy(), or wrapping the body in torch.no_grad() cuts the autograd graph, and "
        "then no model using this softmax can be trained."
    )
    out.sum().backward()
    assert base.grad is not None and torch.isfinite(base.grad).all(), (
        "gradients came back as None/nan; check that every step is a differentiable torch op."
    )


# ===========================================================================
# masked_fill_tensor(x, mask, value)   -- mask==True gets replaced
# ===========================================================================
def test_masked_fill_tensor_fills_masked_positions(ex1):
    fn = ex1.fn("masked_fill_tensor")
    x = torch.randn(4, 5)
    mask = torch.rand(4, 5) < 0.5
    out = fn(x, mask, -1.5)
    assert tuple(out.shape) == (4, 5), f"shape must be unchanged, got {tuple(out.shape)}"
    assert torch.equal(out[mask], torch.full_like(out[mask], -1.5)), (
        "every position with mask==True must hold `value`. Remember the convention in this "
        "notebook: True marks the entries to REPLACE, not the ones to keep -- if your result "
        "is inverted you need the logical complement."
    )
    assert torch.equal(out[~mask], x[~mask]), (
        "positions with mask==False must be copied over bit-for-bit; they are not to be touched."
    )


def test_masked_fill_tensor_does_not_modify_input(ex1):
    fn = ex1.fn("masked_fill_tensor")
    x = torch.randn(4, 5)
    snapshot = x.clone()
    mask = torch.rand(4, 5) < 0.5
    out = fn(x, mask, -1.5)
    assert torch.equal(x, snapshot), (
        "x was modified in place. `x.masked_fill_(...)` and `x[mask] = value` both edit the "
        "caller's tensor; the docstring asks for a COPY (note the trailing underscore is what "
        "marks the in-place variants in torch)."
    )
    out[0, 0] = 12345.0
    assert torch.equal(x, snapshot), (
        "the returned tensor shares storage with x: writing into the result changed x. Return a "
        "genuinely new tensor rather than a view/alias of the input."
    )


def test_masked_fill_tensor_broadcasts_mask(ex1):
    fn = ex1.fn("masked_fill_tensor")
    x = torch.randn(AB, AT)
    mask = torch.tensor([False, True, False, True])          # (T,) -> broadcast over B
    out = fn(x, mask, 0.0)
    wide = torch.broadcast_to(mask, x.shape)
    assert torch.equal(out[wide], torch.zeros_like(out[wide])) and torch.equal(out[~wide], x[~wide]), (
        "a mask of shape (T,) must broadcast against x of shape (B,T) -- the same rules as any "
        "other torch broadcast, aligning from the trailing dimension, so the same column is "
        "masked in every batch item."
    )

    x4 = torch.randn(AB, AH, AT, AT)
    m4 = (torch.rand(1, 1, AT, AT) < 0.5)
    out4 = fn(x4, m4, -9.0)
    wide4 = torch.broadcast_to(m4, x4.shape)
    assert torch.equal(out4[wide4], torch.full_like(out4[wide4], -9.0)), (
        "a (1,1,T,T) mask must broadcast over the batch and head dims -- this is exactly how a "
        "causal mask gets applied to (B,H,T,T) logits later on."
    )
    assert torch.equal(out4[~wide4], x4[~wide4]), "unmasked entries stay untouched under broadcasting."


def test_masked_fill_tensor_all_false_mask(ex1):
    fn = ex1.fn("masked_fill_tensor")
    x = torch.randn(3, 4)
    snapshot = x.clone()
    out = fn(x, torch.zeros(3, 4, dtype=torch.bool), -7.0)
    assert torch.equal(out, snapshot), (
        "with nothing masked the result must equal x exactly -- an all-False mask replaces "
        "nothing. If everything became `value` your mask logic is inverted."
    )
    assert torch.equal(x, snapshot), "x must not change."


def test_masked_fill_tensor_all_true_mask(ex1):
    fn = ex1.fn("masked_fill_tensor")
    x = torch.randn(3, 4)
    out = fn(x, torch.ones(3, 4, dtype=torch.bool), 2.5)
    assert torch.equal(out, torch.full((3, 4), 2.5)), (
        "with everything masked the result must be `value` everywhere."
    )


def test_masked_fill_tensor_preserves_dtype_and_accepts_inf(ex1):
    fn = ex1.fn("masked_fill_tensor")
    x = torch.randn(3, 4, dtype=torch.float64)
    mask = torch.rand(3, 4) < 0.5
    out = fn(x, mask, float("-inf"))
    assert out.dtype == torch.float64, (
        f"expected dtype float64 (x's dtype) but got {out.dtype} -- filling must not silently "
        f"promote or demote the tensor."
    )
    assert torch.isneginf(out[mask]).all(), (
        "-inf must be storable as the fill value; that is the value you would use to kill a "
        "logit completely before a softmax."
    )
    assert torch.equal(out[~mask], x[~mask]), "unmasked entries must survive untouched."


# ===========================================================================
# masked_softmax(x, mask, dim=-1)   -- mask==True means INVALID (probability 0)
# ===========================================================================
def test_masked_softmax_exactly_zero_at_masked_positions(ex1):
    fn = ex1.fn("masked_softmax")
    x = torch.randn(4, 6) * 2.0
    mask = torch.rand(4, 6) < 0.4
    mask[:, 0] = False  # keep at least one valid entry per row
    out = fn(x, mask, dim=-1)
    assert torch.isfinite(out).all(), "output must be finite everywhere."
    assert (out[mask] == 0).all(), (
        f"masked positions must be EXACTLY 0.0, got a maximum of {out[mask].abs().max().item():.3e}. "
        f"Mask BEFORE the softmax (set those logits to a large negative number so exp() "
        f"underflows to 0); zeroing afterwards without renormalising is not the same thing."
    )


def test_masked_softmax_sums_to_one_over_valid(ex1):
    fn = ex1.fn("masked_softmax")
    x = torch.randn(4, 6, dtype=torch.float64) * 2.0
    mask = torch.rand(4, 6) < 0.4
    mask[:, 0] = False
    out = fn(x, mask, dim=-1)
    s = out.sum(dim=-1)
    assert torch.allclose(s, torch.ones(4, dtype=torch.float64), atol=1e-8), (
        f"the surviving entries must still be a probability distribution summing to 1, got "
        f"{s.tolist()}. If you zero out masked entries AFTER the softmax the rest no longer "
        f"sums to 1 -- the mass has to be redistributed, which is what masking before the "
        f"softmax does for you."
    )


def test_masked_softmax_matches_reference(ex1):
    fn = ex1.fn("masked_softmax")
    x = torch.randn(4, 6, dtype=torch.float64) * 2.0
    mask = torch.rand(4, 6) < 0.4
    mask[:, 0] = False
    out = fn(x, mask, dim=-1)
    ref = _masked_softmax_reference(x, mask, dim=-1)
    assert torch.allclose(out, ref, atol=1e-8), (
        "the valid entries must carry exactly the softmax of the valid logits, as if the masked "
        "ones had never existed."
    )


def test_masked_softmax_fully_masked_row_is_all_zeros(ex1):
    fn = ex1.fn("masked_softmax")
    x = torch.randn(3, 5)
    mask = torch.zeros(3, 5, dtype=torch.bool)
    mask[1] = True  # row 1 is entirely invalid
    out = fn(x, mask, dim=-1)
    assert torch.isfinite(out).all(), (
        "an entirely masked row produced nan/inf. Filling with -inf makes every term exp(-inf)=0 "
        "and the division becomes 0/0 -- the docstring asks you to return zeros for such a slice "
        "instead, so detect it (does the mask cover the whole slice?) and hand back zeros."
    )
    assert (out[1] == 0).all(), (
        f"a fully masked slice must be all zeros, got {out[1].tolist()}. It is not a probability "
        f"distribution: there is nothing left to distribute the mass over."
    )
    assert torch.allclose(out[0].sum(), torch.tensor(1.0), atol=1e-6), (
        "the other rows must be unaffected and still sum to 1."
    )


def test_masked_softmax_is_numerically_stable(ex1):
    fn = ex1.fn("masked_softmax")
    x = torch.randn(2, 5)
    x[0, 0] = 1e30      # huge valid logit
    x[1, 1] = 1e30      # huge logit that is masked away
    mask = torch.zeros(2, 5, dtype=torch.bool)
    mask[0, 3] = True
    mask[1, 1] = True
    out = fn(x, mask, dim=-1)
    assert torch.isfinite(out).all(), (
        "a huge logit made the output non-finite -- reuse your stable_softmax (shift by the max) "
        "rather than a raw exp()/sum()."
    )
    assert torch.allclose(out.sum(dim=-1), torch.ones(2), atol=1e-6)
    assert (out[mask] == 0).all(), "masked entries stay exactly 0 even next to huge logits."
    assert out[0, 0] == pytest.approx(1.0, abs=1e-6), (
        "the huge VALID logit should take essentially all the mass of its row."
    )
    assert out[1, 1] == 0.0, (
        "the huge logit at a MASKED position must get probability 0 -- mask first, then softmax, "
        "otherwise the value you are trying to hide dominates the row."
    )


def test_masked_softmax_dim_zero(ex1):
    fn = ex1.fn("masked_softmax")
    x = torch.randn(4, 3, dtype=torch.float64)
    mask = torch.zeros(4, 3, dtype=torch.bool)
    mask[0, 0] = True
    mask[2, 1] = True
    out = fn(x, mask, dim=0)
    ref = _masked_softmax_reference(x, mask, dim=0)
    assert torch.allclose(out, ref, atol=1e-8), (
        "dim=0 must normalise down the columns; pass the `dim` you were given to every reduction "
        "instead of assuming the last axis."
    )
    assert torch.allclose(out.sum(dim=0), torch.ones(3, dtype=torch.float64), atol=1e-8), (
        "with dim=0 each column of valid entries must sum to 1."
    )
    assert (out[mask] == 0).all(), "masked entries are exactly 0 for any `dim`."


def test_masked_softmax_does_not_modify_inputs(ex1):
    fn = ex1.fn("masked_softmax")
    x = torch.randn(3, 5)
    mask = torch.rand(3, 5) < 0.4
    mask[:, 0] = False
    x_snap, m_snap = x.clone(), mask.clone()
    fn(x, mask, dim=-1)
    assert torch.equal(x, x_snap), (
        "x was modified in place. Masking must produce a new tensor (that is why "
        "masked_fill_tensor returns a copy) -- the caller still needs its logits."
    )
    assert torch.equal(mask, m_snap), "the mask must not be modified either."


def test_masked_softmax_gradients_flow(ex1):
    fn = ex1.fn("masked_softmax")
    base = torch.randn(3, 5, requires_grad=True)
    mask = torch.zeros(3, 5, dtype=torch.bool)
    mask[:, 2] = True
    out = fn(base * 1.0, mask, dim=-1)
    assert out.requires_grad, (
        "the output no longer tracks gradients -- attention masking sits in the middle of a "
        "network, so it has to stay inside the autograd graph."
    )
    out.sum().backward()
    assert base.grad is not None and torch.isfinite(base.grad).all(), (
        "gradients are None or nan. nan usually comes from filling with -inf and then "
        "multiplying by zero somewhere: a large finite negative number is the safer fill."
    )


# ===========================================================================
# make_causal_mask(T, device=None)   -- True == NOT allowed (strictly future)
# ===========================================================================
def test_make_causal_mask_matches_docstring_example(ex1):
    fn = ex1.fn("make_causal_mask")
    F, Tr = False, True
    expected = torch.tensor(
        [[F, Tr, Tr, Tr],
         [F, F, Tr, Tr],
         [F, F, F, Tr],
         [F, F, F, F]]
    )
    out = fn(4)
    assert tuple(out.shape) == (4, 4), f"expected shape (4,4), got {tuple(out.shape)}"
    assert torch.equal(out, expected), (
        f"the mask does not match the example in the docstring.\nexpected:\n{expected}\ngot:\n{out}\n"
        f"True means 'position j is in the FUTURE of position i and must be blocked', so the "
        f"True entries sit strictly ABOVE the diagonal (j > i). An all-False-above/True-below "
        f"result is the transpose; a mask that includes the diagonal forbids a token from "
        f"attending to itself."
    )


def test_make_causal_mask_dtype_is_bool(ex1):
    fn = ex1.fn("make_causal_mask")
    out = fn(5)
    assert out.dtype == torch.bool, (
        f"expected dtype torch.bool but got {out.dtype}. Masks are boolean here: masked_fill and "
        f"boolean indexing both require bool, and a float 0/1 mask would be interpreted as "
        f"indices instead."
    )


def test_make_causal_mask_general_size(ex1):
    fn = ex1.fn("make_causal_mask")
    for t in (1, 2, 6):
        out = fn(t)
        assert tuple(out.shape) == (t, t), f"T={t}: expected shape ({t},{t}), got {tuple(out.shape)}"
        assert torch.equal(out, _causal_reference(t)), (
            f"T={t}: wrong pattern. Check with the rule mask[i,j] = (j > i)."
        )


def test_make_causal_mask_diagonal_is_allowed(ex1):
    fn = ex1.fn("make_causal_mask")
    out = fn(6)
    assert not out.diagonal().any(), (
        "the diagonal must be False: a token IS allowed to attend to itself. Off-by-one here "
        "(diagonal=0 instead of diagonal=1) blinds every position to its own key."
    )
    assert not torch.tril(out, diagonal=-1).any(), (
        "everything strictly below the diagonal must be False: attending to the PAST is exactly "
        "what a causal model is allowed to do."
    )


def test_make_causal_mask_t_equals_one(ex1):
    fn = ex1.fn("make_causal_mask")
    out = fn(1)
    assert tuple(out.shape) == (1, 1) and out.item() is False, (
        f"for T=1 the only position may attend to itself, so the mask is [[False]], got {out}."
    )


def test_make_causal_mask_honours_device(ex1):
    fn = ex1.fn("make_causal_mask")
    assert fn(4).device.type == "cpu", "with device=None the default device (cpu here) is used."
    try:
        torch.zeros(2, 2, dtype=torch.bool, device="meta")
    except Exception:  # pragma: no cover - environment without the meta device
        pytest.skip("this torch build has no 'meta' device to test device forwarding with")
    for dev in ("meta", torch.device("meta")):
        out = fn(4, device=dev)
        assert out.device.type == "meta", (
            f"make_causal_mask(4, device={dev!r}) returned a tensor on {out.device}. The device "
            f"you are handed has to reach the creation call itself -- otherwise every use of "
            f"this mask on a GPU triggers a cross-device error. Note the argument may be a "
            f"plain string as well as a torch.device."
        )
        assert out.dtype == torch.bool and tuple(out.shape) == (4, 4)


# ===========================================================================
# apply_causal_mask(attn_logits, value=-1e9)
# ===========================================================================
def test_apply_causal_mask_2d(ex1):
    fn = ex1.fn("apply_causal_mask")
    x = torch.randn(AT, AT)
    out = fn(x)
    causal = _causal_reference(AT)
    assert tuple(out.shape) == (AT, AT), f"shape must be unchanged, got {tuple(out.shape)}"
    assert torch.equal(out[causal], torch.full_like(out[causal], -1e9)), (
        "future positions (strictly above the diagonal) must all hold the fill value, -1e9 by "
        "default."
    )
    assert torch.equal(out[~causal], x[~causal]), (
        "allowed positions must be copied bit-for-bit; do not rescale or re-centre the logits "
        "you are keeping."
    )


@pytest.mark.parametrize("lead", [(), (AB,), (AB, AH)])
def test_apply_causal_mask_broadcasts_over_leading_dims(ex1, lead):
    fn = ex1.fn("apply_causal_mask")
    x = torch.randn(*lead, AT, AT)
    out = fn(x)
    causal = _causal_reference(AT).expand(*lead, AT, AT)
    assert tuple(out.shape) == tuple(x.shape), (
        f"shape must be unchanged for leading dims {lead}, got {tuple(out.shape)}"
    )
    assert torch.equal(out[causal], torch.full_like(out[causal], -1e9)), (
        f"with leading dims {lead} the (T,T) mask must be broadcast across every batch and head. "
        f"Build the mask for the last two dims only and let broadcasting align it from the "
        f"trailing axes -- never assume a fixed number of leading dims."
    )
    assert torch.equal(out[~causal], x[~causal]), (
        f"allowed positions must stay bit-identical for leading dims {lead}."
    )


def test_apply_causal_mask_custom_value(ex1):
    fn = ex1.fn("apply_causal_mask")
    x = torch.randn(AT, AT)
    causal = _causal_reference(AT)

    out = fn(x, value=-5.0)
    assert torch.equal(out[causal], torch.full_like(out[causal], -5.0)), (
        "the `value` argument must actually be used -- do not hard-code -1e9 in the body."
    )

    out_inf = fn(x, value=float("-inf"))
    assert torch.isneginf(out_inf[causal]).all(), (
        "-inf must work as a fill value too (it is the mathematically exact choice; -1e9 is the "
        "practical one because it never produces nan)."
    )
    assert torch.equal(out_inf[~causal], x[~causal])


def test_apply_causal_mask_does_not_modify_input(ex1):
    fn = ex1.fn("apply_causal_mask")
    x = torch.randn(AB, AH, AT, AT)
    snapshot = x.clone()
    out = fn(x)
    assert torch.equal(x, snapshot), (
        "attn_logits was modified in place. Reuse masked_fill_tensor (which returns a copy) -- "
        "the caller may still need the raw logits, e.g. for debugging or for a second mask."
    )
    out[..., 0, 0] = 1234.0
    assert torch.equal(x, snapshot), (
        "the returned tensor aliases attn_logits: writing into the result changed the input."
    )


def test_apply_causal_mask_preserves_dtype_and_t_equals_one(ex1):
    fn = ex1.fn("apply_causal_mask")
    x = torch.randn(2, 4, 4, dtype=torch.float64)
    out = fn(x)
    assert out.dtype == torch.float64, (
        f"expected dtype float64 (the dtype of attn_logits) but got {out.dtype}."
    )
    single = torch.randn(AB, 1, 1)
    assert torch.equal(fn(single), single), (
        "for T=1 nothing is in the future, so the logits must come back completely unchanged."
    )


def test_apply_causal_mask_softmax_is_causal(ex1):
    """End-to-end sanity: masked logits must vanish under a softmax over the key axis."""
    fn = ex1.fn("apply_causal_mask")
    x = torch.randn(AB, AH, AT, AT)
    probs = _softmax_reference(fn(x), dim=-1)
    causal = _causal_reference(AT).expand(AB, AH, AT, AT)
    assert probs[causal].abs().max().item() < 1e-12, (
        "after softmax, the attention probability of every future position must be (numerically) "
        "zero. If it is not, your fill value is not negative enough relative to the logits, or "
        "the mask is not covering the future half."
    )
    assert torch.allclose(probs.sum(dim=-1), torch.ones(AB, AH, AT), atol=1e-6), (
        "each query still distributes probability 1 over the keys it is allowed to see."
    )
