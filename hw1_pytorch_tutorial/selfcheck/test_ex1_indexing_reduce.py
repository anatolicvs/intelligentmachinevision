"""Self-check for ex1: indexing, broadcasting and reduction (notebook cells 19-30).

Symbols covered:
    slice_rows, select_columns, get_diagonal, set_subtensor, gather_rows,
    sum_over_dim, mean_over_dim, max_over_dim, argmax_over_dim, broadcast_add_vector

How to read a failure: the assertion message names the *concept* that broke, not the
line of code that would fix it. That is deliberate -- work out the fix from the concept.

    PASSED   correct
    FAILED   implemented, but it does not match the documented contract
    SKIPPED  still a TODO
"""

from __future__ import annotations

import ast

import pytest
import torch


# --------------------------------------------------------------------------- helpers


def _tensor(out, name):
    """Every function in this section returns a tensor. Say so loudly if it doesn't."""
    assert isinstance(out, torch.Tensor), (
        f"{name} must return a torch.Tensor, but returned {type(out).__name__}. "
        "Stay inside torch -- a detour through a Python list or numpy loses dtype, "
        "device and autograd."
    )
    return out


def _same_storage(a: torch.Tensor, b: torch.Tensor) -> bool:
    """True when a and b are backed by the same memory (one is a view of the other)."""
    try:
        return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()
    except Exception:  # pragma: no cover - exotic tensor kinds
        return a.data_ptr() == b.data_ptr()


def _assert_untouched(x, snapshot, name, what="input x"):
    assert torch.equal(x, snapshot), (
        f"{name} modified its {what} in place. This function is out-of-place: the caller's "
        f"tensor must come back bit-identical.\n  before: {snapshot}\n  after:  {x}\n"
        "In-place ops (`t[i] = v`, `t.add_(v)`, `t += v`) write through to the caller's "
        "memory -- work on a copy instead."
    )


def _has_python_loop(src: str) -> bool:
    """True if the definition contains a for/while loop or a comprehension."""
    try:
        tree = ast.parse(src)
    except SyntaxError:  # cannot judge -> do not accuse the student
        return False
    return any(
        isinstance(n, (ast.For, ast.AsyncFor, ast.While, ast.comprehension))
        for n in ast.walk(tree)
    )


# =========================================================================== slice_rows


def test_slice_rows_values_and_shape(ex1):
    fn = ex1.fn("slice_rows")
    x = torch.arange(12).reshape(4, 3)
    out = _tensor(fn(x, 1, 3), "slice_rows")
    assert out.shape == (2, 3), (
        f"slice_rows(x, 1, 3) on a (4, 3) tensor must have shape (2, 3), got {tuple(out.shape)}. "
        "Rows are dimension 0: `end - start` rows survive and every column comes along. "
        f"Shape {tuple(out.shape)} usually means you sliced the column axis instead."
    )
    assert torch.equal(out, x[1:3, :]), (
        f"slice_rows(x, 1, 3) must be exactly rows 1 and 2 (`end` is exclusive, as everywhere "
        f"in Python).\n  expected:\n{x[1:3, :]}\n  got:\n{out}\n"
        "An off-by-one here means you treated `end` as inclusive."
    )


def test_slice_rows_preserves_dtype_and_leaves_input_alone(ex1):
    fn = ex1.fn("slice_rows")
    x = torch.randn(5, 4, dtype=torch.float64)
    snap = x.clone()
    out = _tensor(fn(x, 2, 5), "slice_rows")
    assert out.dtype == torch.float64, (
        f"slice_rows changed the dtype from float64 to {out.dtype}. Slicing never converts -- "
        "if the dtype moved, you rebuilt the tensor instead of indexing it."
    )
    assert torch.equal(out, x[2:5, :]), "slice_rows(x, 2, 5) must equal rows 2, 3 and 4 of x."
    _assert_untouched(x, snap, "slice_rows")


def test_slice_rows_empty_range(ex1):
    fn = ex1.fn("slice_rows")
    x = torch.arange(12).reshape(4, 3)
    out = _tensor(fn(x, 2, 2), "slice_rows")
    assert out.shape == (0, 3), (
        f"slice_rows(x, 2, 2) must produce an empty selection of shape (0, 3), got "
        f"{tuple(out.shape)}. An empty slice is legal in torch and keeps the trailing dims -- "
        "special-casing it (or returning None) breaks callers that just want a shape."
    )


# ======================================================================= select_columns


def test_select_columns_respects_requested_order(ex1):
    fn = ex1.fn("select_columns")
    x = torch.arange(12).reshape(4, 3)
    out = _tensor(fn(x, [2, 0]), "select_columns")
    assert out.shape == (4, 2), (
        f"select_columns(x, [2, 0]) on a (4, 3) tensor must have shape (4, 2) -- all rows, "
        f"one column per requested index. Got {tuple(out.shape)}; if you got (2, 3) you "
        "indexed the row axis."
    )
    assert torch.equal(out, x[:, [2, 0]]), (
        f"select_columns must return the columns in the order asked for: column 2 first, then "
        f"column 0.\n  expected:\n{x[:, [2, 0]]}\n  got:\n{out}\n"
        "Getting the sorted order back means the indices were used as a set/range rather than "
        "as an ordered index."
    )


def test_select_columns_single_column_keeps_2d(ex1):
    fn = ex1.fn("select_columns")
    x = torch.arange(12).reshape(4, 3)
    out = _tensor(fn(x, [1]), "select_columns")
    assert out.shape == (4, 1), (
        f"select_columns(x, [1]) must stay 2D with shape (4, 1), got {tuple(out.shape)}. "
        "Indexing with a *sequence* of one index keeps the axis; indexing with the bare int 1 "
        "would drop it. The caller asked for a list, so the axis stays."
    )
    assert torch.equal(out.reshape(-1), x[:, 1]), "select_columns([1]) must contain column 1 of x."


def test_select_columns_accepts_tuple_and_duplicates(ex1):
    fn = ex1.fn("select_columns")
    x = torch.arange(12).reshape(4, 3)
    out = _tensor(fn(x, (1, 1, 0)), "select_columns")
    assert out.shape == (4, 3), (
        f"select_columns(x, (1, 1, 0)) must have shape (4, 3): one output column per entry of "
        f"`cols`, duplicates included. Got {tuple(out.shape)} -- de-duplicating the indices is "
        "not part of the contract, and the signature says any Sequence[int] (tuple included)."
    )
    assert torch.equal(out, x[:, [1, 1, 0]]), (
        "Repeating an index must repeat the column -- gather-style indexing reads each index "
        "independently."
    )


def test_select_columns_returns_independent_copy(ex1):
    fn = ex1.fn("select_columns")
    x = torch.arange(12).reshape(4, 3).clone()
    snap = x.clone()
    out = _tensor(fn(x, [0, 2]), "select_columns")
    _assert_untouched(x, snap, "select_columns")
    out[0, 0] = -999
    assert torch.equal(x, snap), (
        "Writing into the result of select_columns changed the original x, so you handed back a "
        "view onto x's memory. Fancy indexing with a list of indices allocates a fresh tensor; "
        "a stride trick that aliases the input is not equivalent here."
    )


# ========================================================================= get_diagonal


def test_get_diagonal_square(ex1):
    fn = ex1.fn("get_diagonal")
    x = torch.tensor([[1, 2], [3, 4]])
    out = _tensor(fn(x), "get_diagonal")
    assert out.ndim == 1, (
        f"get_diagonal must return a 1D vector of the diagonal entries, but got shape "
        f"{tuple(out.shape)} ({out.ndim}D). A 2D result means you built a diagonal *matrix* "
        "instead of extracting the diagonal -- the same torch helper does both, depending on "
        "whether its input is 1D or 2D."
    )
    assert torch.equal(out, torch.tensor([1, 4])), (
        f"get_diagonal([[1, 2], [3, 4]]) must be [1, 4] (entries x[i, i]), got {out}."
    )


def test_get_diagonal_rectangular(ex1):
    fn = ex1.fn("get_diagonal")
    wide = torch.arange(15).reshape(3, 5)  # diagonal entries 0, 6, 12
    tall = torch.arange(15).reshape(5, 3)  # diagonal entries 0, 4, 8
    out_wide = _tensor(fn(wide), "get_diagonal")
    out_tall = _tensor(fn(tall), "get_diagonal")
    assert torch.equal(out_wide, torch.tensor([0, 6, 12])), (
        f"On a (3, 5) tensor the diagonal is min(3, 5) = 3 entries long: [0, 6, 12], got "
        f"{out_wide}. Do not assume the input is square."
    )
    assert torch.equal(out_tall, torch.tensor([0, 4, 8])), (
        f"On a (5, 3) tensor the diagonal is min(5, 3) = 3 entries long: [0, 4, 8], got "
        f"{out_tall}. Walking i over x.shape[0] runs off the end of the columns."
    )


def test_get_diagonal_preserves_dtype_and_input(ex1):
    fn = ex1.fn("get_diagonal")
    x = torch.randn(4, 4, dtype=torch.float64)
    snap = x.clone()
    out = _tensor(fn(x), "get_diagonal")
    assert out.dtype == torch.float64, (
        f"get_diagonal changed the dtype from float64 to {out.dtype}. Extracting elements never "
        "converts them."
    )
    by_hand = torch.stack([x[i, i] for i in range(4)])
    assert torch.equal(out, by_hand), (
        f"get_diagonal must return x[i, i] for every i: {by_hand}, got {out}."
    )
    _assert_untouched(x, snap, "get_diagonal")


# ======================================================================== set_subtensor


def test_set_subtensor_sets_only_the_target_element(ex1):
    fn = ex1.fn("set_subtensor")
    x = torch.zeros(2, 2)
    out = _tensor(fn(x, 0, 1, 5.0), "set_subtensor")
    expected = torch.tensor([[0.0, 5.0], [0.0, 0.0]])
    assert out.shape == x.shape, (
        f"set_subtensor must return a tensor of the same shape as x, got {tuple(out.shape)} "
        f"instead of {tuple(x.shape)}."
    )
    assert torch.equal(out, expected), (
        f"set_subtensor(x, 0, 1, 5.0) must change exactly the element at row 0, column 1.\n"
        f"  expected:\n{expected}\n  got:\n{out}\n"
        "If the 5.0 landed at [1, 0] you swapped the row and column arguments; if a whole row or "
        "column changed, one index was left as a full slice."
    )


def test_set_subtensor_does_not_modify_the_caller_tensor(ex1):
    fn = ex1.fn("set_subtensor")
    x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    snap = x.clone()
    fn(x, 1, 2, -7.0)
    assert torch.equal(x, snap), (
        "set_subtensor mutated the caller's tensor. Its docstring says *return a copy of x* -- "
        "the caller must still see the original values afterwards.\n"
        f"  x before:\n{snap}\n  x after:\n{x}\n"
        "Assigning into a tensor writes through to its memory, so the copy has to happen first."
    )


def test_set_subtensor_result_does_not_share_storage_with_input(ex1):
    fn = ex1.fn("set_subtensor")
    x = torch.zeros(3, 3)
    out = _tensor(fn(x, 2, 2, 1.0), "set_subtensor")
    assert out is not x, (
        "set_subtensor returned the very same object it was given. The contract is a copy, so "
        "`out is x` must be False."
    )
    assert not _same_storage(out, x), (
        "set_subtensor returned a tensor that shares storage with x (a view), so later writes to "
        "the result will leak back into the caller's tensor. Check this in the notebook with "
        "`out.data_ptr() == x.data_ptr()` -- it must be False."
    )
    out[0, 0] = 42.0
    assert x[0, 0].item() == 0.0, (
        "Writing into set_subtensor's result changed x, which proves the two tensors share "
        "memory. A real copy is independent from then on."
    )


def test_set_subtensor_preserves_dtype(ex1):
    fn = ex1.fn("set_subtensor")
    x = torch.zeros(2, 3, dtype=torch.float64)
    out = _tensor(fn(x, 1, 2, 3.5), "set_subtensor")
    assert out.dtype == torch.float64, (
        f"set_subtensor changed the dtype from float64 (the dtype it was handed) to {out.dtype}. "
        "Rebuilding the tensor from Python values re-infers the dtype -- copying x keeps it."
    )
    assert out[1, 2].item() == pytest.approx(3.5), "The written value must survive the copy."


def test_set_subtensor_calls_are_independent(ex1):
    fn = ex1.fn("set_subtensor")
    x = torch.zeros(2, 2)
    first = _tensor(fn(x, 0, 0, 1.0), "set_subtensor")
    second = _tensor(fn(x, 1, 1, 2.0), "set_subtensor")
    assert first[1, 1].item() == 0.0 and second[0, 0].item() == 0.0, (
        "Two calls on the same x must not see each other's edits.\n"
        f"  first  =\n{first}\n  second =\n{second}\n"
        "Both edits showing up in one result means both calls wrote into the same underlying "
        "buffer instead of each getting its own copy."
    )


# ========================================================================== gather_rows


def test_gather_rows_respects_index_order(ex1):
    fn = ex1.fn("gather_rows")
    x = torch.tensor([[10, 11], [20, 21], [30, 31]])
    idx = torch.tensor([2, 0])
    out = _tensor(fn(x, idx), "gather_rows")
    expected = torch.tensor([[30, 31], [10, 11]])
    assert out.shape == (2, 2), (
        f"gather_rows must return one row per index: shape (len(row_indices), x.shape[1]) = "
        f"(2, 2), got {tuple(out.shape)}."
    )
    assert torch.equal(out, expected), (
        f"gather_rows must emit rows in the order given by row_indices ([2, 0] -> row 2 first).\n"
        f"  expected:\n{expected}\n  got:\n{out}\n"
        "Getting rows 0 and 2 in ascending order means the indices were treated as a mask or a "
        "set rather than as an ordered lookup."
    )


def test_gather_rows_allows_repeated_indices(ex1):
    fn = ex1.fn("gather_rows")
    x = torch.arange(9).reshape(3, 3)
    idx = torch.tensor([1, 1, 0, 2])
    out = _tensor(fn(x, idx), "gather_rows")
    assert out.shape == (4, 3), (
        f"gather_rows with 4 indices must return 4 rows, got {tuple(out.shape)}. The output "
        "length is len(row_indices), which is independent of x.shape[0] -- it may be longer, "
        "shorter, and may repeat."
    )
    assert torch.equal(out, x[idx]), (
        f"Each output row i must be x[row_indices[i]].\n  expected:\n{x[idx]}\n  got:\n{out}"
    )


def test_gather_rows_preserves_dtype_and_row_content(ex1):
    fn = ex1.fn("gather_rows")
    x = torch.randn(5, 3, dtype=torch.float64)
    idx = torch.tensor([4, 1, 4, 0])
    out = _tensor(fn(x, idx), "gather_rows")
    assert out.dtype == torch.float64, (
        f"gather_rows changed the dtype from float64 to {out.dtype}; selecting rows never "
        "converts values."
    )
    for i, r in enumerate(idx.tolist()):
        assert torch.equal(out[i], x[r]), (
            f"Output row {i} should be a full copy of x[{r}] ({x[r]}), got {out[i]}. A whole row "
            "means every column, not one element of it."
        )


def test_gather_rows_returns_independent_copy(ex1):
    fn = ex1.fn("gather_rows")
    x = torch.arange(6).reshape(3, 2).clone()
    snap = x.clone()
    out = _tensor(fn(x, torch.tensor([2, 0])), "gather_rows")
    _assert_untouched(x, snap, "gather_rows")
    out[0, 0] = -1
    assert torch.equal(x, snap), (
        "Writing into gather_rows' result changed x, so the result aliases x's memory. Index "
        "selection with an index tensor allocates a new tensor -- the caller's data must be safe "
        "from later edits to the result."
    )


# ========================================================================= sum_over_dim


def test_sum_over_dim_values_and_reduced_shape(ex1):
    fn = ex1.fn("sum_over_dim")
    x = torch.randn(2, 3, 4)
    for dim in (0, 1, 2):
        out = _tensor(fn(x, dim), "sum_over_dim")
        expected = x.sum(dim=dim)
        assert out.shape == expected.shape, (
            f"sum_over_dim(x, dim={dim}) on a (2, 3, 4) tensor must have shape "
            f"{tuple(expected.shape)} (that axis is removed because keepdim defaults to False), "
            f"got {tuple(out.shape)}. A scalar result means you summed the whole tensor and "
            "ignored `dim`."
        )
        assert torch.allclose(out, expected, atol=1e-6), (
            f"sum_over_dim(x, dim={dim}) does not match x.sum(dim={dim}); the values are summed "
            "along the wrong axis."
        )


def test_sum_over_dim_keepdim(ex1):
    fn = ex1.fn("sum_over_dim")
    x = torch.randn(2, 3, 4)
    out = _tensor(fn(x, 1, keepdim=True), "sum_over_dim")
    assert out.shape == (2, 1, 4), (
        f"sum_over_dim(x, dim=1, keepdim=True) must keep the reduced axis as size 1 -> (2, 1, 4), "
        f"got {tuple(out.shape)}. keepdim is not decoration: (2, 1, 4) broadcasts back against "
        "the original (2, 3, 4), while (2, 4) does not. Forward the flag to the reduction instead "
        "of hard-coding it."
    )
    assert torch.allclose(out, x.sum(dim=1, keepdim=True), atol=1e-6), (
        "The values under keepdim=True must be the same numbers as with keepdim=False, only the "
        "shape changes."
    )


def test_sum_over_dim_negative_dim(ex1):
    fn = ex1.fn("sum_over_dim")
    x = torch.randn(2, 3, 4)
    out = _tensor(fn(x, -1), "sum_over_dim")
    assert out.shape == (2, 3) and torch.allclose(out, x.sum(dim=-1), atol=1e-6), (
        f"sum_over_dim(x, dim=-1) must reduce the LAST axis, giving shape (2, 3); got "
        f"{tuple(out.shape)}. Negative dims count from the right and torch handles them for free "
        "-- converting the dim yourself (e.g. abs(), or indexing x.shape[dim]) breaks this."
    )


def test_sum_over_dim_preserves_dtype_and_input(ex1):
    fn = ex1.fn("sum_over_dim")
    x = torch.ones(2, 3, dtype=torch.int64)
    snap = x.clone()
    out = _tensor(fn(x, 1), "sum_over_dim")
    assert out.dtype == torch.int64, (
        f"Summing an int64 tensor must stay int64, got {out.dtype}. Casting to float 'to be safe' "
        "silently changes the contract (and the memory) of every downstream op."
    )
    assert torch.equal(out, torch.tensor([3, 3])), "sum over dim=1 of a (2, 3) ones tensor is [3, 3]."
    _assert_untouched(x, snap, "sum_over_dim")


# ======================================================================== mean_over_dim


def test_mean_over_dim_values_and_reduced_shape(ex1):
    fn = ex1.fn("mean_over_dim")
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    out = _tensor(fn(x, 0), "mean_over_dim")
    assert out.shape == (2,), (
        f"mean_over_dim(x, dim=0) on a (2, 2) tensor must have shape (2,), got "
        f"{tuple(out.shape)} -- dim=0 averages *down the rows*, one number per column."
    )
    assert torch.allclose(out, torch.tensor([2.0, 3.0])), (
        f"mean over dim=0 of [[1, 2], [3, 4]] is [2.0, 3.0], got {out}. If you got [1.5, 3.5] you "
        "averaged along dim=1 instead."
    )
    x3 = torch.randn(2, 3, 4)
    assert torch.allclose(_tensor(fn(x3, 2), "mean_over_dim"), x3.mean(dim=2), atol=1e-6), (
        "mean_over_dim must divide by the size of the reduced dimension only -- dividing by "
        "x.numel() turns it into a global average."
    )


def test_mean_over_dim_keepdim_and_negative_dim(ex1):
    fn = ex1.fn("mean_over_dim")
    x = torch.randn(2, 3, 4)
    kept = _tensor(fn(x, 1, keepdim=True), "mean_over_dim")
    assert kept.shape == (2, 1, 4), (
        f"mean_over_dim(x, dim=1, keepdim=True) must give (2, 1, 4), got {tuple(kept.shape)}. "
        "That size-1 axis is what lets `x - m` broadcast when you centre a tensor."
    )
    assert torch.allclose(kept, x.mean(dim=1, keepdim=True), atol=1e-6), (
        "keepdim must not change the numbers, only the shape."
    )
    neg = _tensor(fn(x, -1), "mean_over_dim")
    assert neg.shape == (2, 3) and torch.allclose(neg, x.mean(dim=-1), atol=1e-6), (
        f"mean_over_dim(x, dim=-1) must average the last axis -> shape (2, 3), got "
        f"{tuple(neg.shape)}. Pass the dim straight through; torch understands negative dims."
    )


def test_mean_over_dim_does_not_truncate_integer_input(ex1):
    fn = ex1.fn("mean_over_dim")
    xi = torch.tensor([[1, 2], [4, 9]])
    try:
        out = fn(xi, 1)
    except (RuntimeError, TypeError):
        return  # torch.mean itself refuses integer input; matching that behaviour is fine
    _tensor(out, "mean_over_dim")
    expected = xi.double().mean(dim=1)
    assert out.dtype.is_floating_point, (
        f"mean_over_dim returned dtype {out.dtype} for an integer input. The mean of [1, 2] is "
        "1.5, which no integer tensor can hold -- torch.mean refuses integer input outright for "
        "exactly this reason. Either match torch (raise) or produce a floating-point result; "
        "silently doing integer division is the one wrong answer."
    )
    assert torch.allclose(out.double(), expected), (
        f"mean over dim=1 of [[1, 2], [4, 9]] is {expected.tolist()}, got {out.tolist()}. "
        "Truncation like this comes from dividing an integer sum by an integer count."
    )


def test_mean_over_dim_preserves_float64_and_input(ex1):
    fn = ex1.fn("mean_over_dim")
    x = torch.randn(4, 6, dtype=torch.float64)
    snap = x.clone()
    out = _tensor(fn(x, 0), "mean_over_dim")
    assert out.dtype == torch.float64, (
        f"mean_over_dim downcast float64 to {out.dtype}. Reductions keep the input's floating "
        "dtype; an explicit .float() throws away half the precision you were handed."
    )
    assert torch.allclose(out, x.mean(dim=0)), "mean over dim=0 must match x.mean(dim=0)."
    _assert_untouched(x, snap, "mean_over_dim")


# ========================================================================= max_over_dim


def test_max_over_dim_returns_values_and_indices_pair(ex1):
    fn = ex1.fn("max_over_dim")
    x = torch.tensor([[1.0, 5.0], [3.0, 2.0]])
    out = fn(x, 1)
    assert not isinstance(out, torch.Tensor), (
        "max_over_dim returned a single tensor, but its signature promises "
        "tuple[Tensor, Tensor]: the max VALUES and the argmax INDICES, so that "
        "`values, idx = max_over_dim(x, dim=1)` works. Reducing with a dim argument gives you "
        "both at once -- returning only the values throws half the answer away."
    )
    assert isinstance(out, (tuple, list)) and len(out) == 2, (
        f"max_over_dim must return exactly 2 things (values, indices), got "
        f"{type(out).__name__} of length {len(out) if hasattr(out, '__len__') else '?'}."
    )
    values, idx = out
    _tensor(values, "max_over_dim values")
    _tensor(idx, "max_over_dim indices")


def test_max_over_dim_values(ex1):
    fn = ex1.fn("max_over_dim")
    x = torch.tensor([[1.0, 5.0], [3.0, 2.0]])
    values, _ = fn(x, 1)
    assert values.shape == (2,), (
        f"max over dim=1 of a (2, 2) tensor gives one value per row -> shape (2,), got "
        f"{tuple(values.shape)}. A 0-dim result means the reduction ignored `dim` and took the "
        "global maximum."
    )
    assert torch.allclose(values, torch.tensor([5.0, 3.0])), (
        f"Row maxima of [[1, 5], [3, 2]] are [5, 3], got {values}. Column maxima ([3, 5]) mean "
        "you reduced dim=0."
    )


def test_max_over_dim_indices_are_integers_and_point_at_the_max(ex1):
    fn = ex1.fn("max_over_dim")
    x = torch.randperm(24).reshape(2, 3, 4).to(torch.float32)  # unique values -> no ties
    values, idx = fn(x, 1)
    ref = x.max(dim=1)
    assert not idx.dtype.is_floating_point, (
        f"The indices returned by max_over_dim have dtype {idx.dtype}. Positions are integers "
        "(torch uses int64) -- a float 'index' cannot be fed back into gather/indexing."
    )
    assert idx.shape == (2, 4), (
        f"indices must have the same reduced shape as the values, (2, 4) here, got "
        f"{tuple(idx.shape)}."
    )
    assert torch.equal(idx.to(torch.int64), ref.indices), (
        f"The indices must say WHERE along dim=1 each maximum sits.\n  expected: {ref.indices}\n"
        f"  got:      {idx}\n"
        "Returning the values twice, or the indices of a different axis, fails here. Sanity "
        "check in the notebook: x.gather(1, idx.unsqueeze(1)).squeeze(1) should reproduce the "
        "values."
    )
    assert torch.allclose(values, ref.values), "values and indices must come from the same reduction."


def test_max_over_dim_negative_dim_and_input_untouched(ex1):
    fn = ex1.fn("max_over_dim")
    x = torch.randperm(12).reshape(3, 4).to(torch.float32)
    snap = x.clone()
    values, idx = fn(x, -1)
    ref = x.max(dim=-1)
    assert values.shape == (3,) and torch.allclose(values, ref.values), (
        f"max_over_dim(x, dim=-1) must reduce the last axis -> shape (3,), got "
        f"{tuple(values.shape)}. Hand the dim to torch as-is; it resolves negatives itself."
    )
    assert torch.equal(idx.to(torch.int64), ref.indices), (
        "With dim=-1 the indices index the last axis (0..3 here)."
    )
    _assert_untouched(x, snap, "max_over_dim")


# ====================================================================== argmax_over_dim


def test_argmax_over_dim_returns_only_indices(ex1):
    fn = ex1.fn("argmax_over_dim")
    x = torch.tensor([[1.0, 5.0], [3.0, 2.0]])
    out = fn(x, 1)
    assert isinstance(out, torch.Tensor), (
        f"argmax_over_dim must return ONE tensor of indices, got {type(out).__name__}. Unlike "
        "max_over_dim (values, indices), this one returns indices only -- if you reused the "
        "value-and-index reduction, unpack it and return just the index part."
    )
    assert not out.dtype.is_floating_point, (
        f"argmax_over_dim returned dtype {out.dtype}. It answers 'which position?', so the "
        "result must be an integer tensor (int64 in torch). A float dtype is the fingerprint of "
        "returning the max VALUES instead of their positions."
    )
    assert torch.equal(out.to(torch.int64), torch.tensor([1, 0])), (
        f"argmax over dim=1 of [[1, 5], [3, 2]] is [1, 0] (column of the row max), got {out}. "
        "The values themselves would be [5, 3] -- that is the classic mix-up here."
    )


def test_argmax_over_dim_shape_and_negative_dim(ex1):
    fn = ex1.fn("argmax_over_dim")
    x = torch.randperm(24).reshape(2, 3, 4).to(torch.float32)
    out0 = _tensor(fn(x, 0), "argmax_over_dim")
    assert out0.shape == (3, 4) and torch.equal(out0.to(torch.int64), x.argmax(dim=0)), (
        f"argmax_over_dim(x, dim=0) on (2, 3, 4) must have shape (3, 4) (the reduced axis "
        f"disappears), got {tuple(out0.shape)}. A scalar means the dim argument was dropped and "
        "torch flattened the tensor first."
    )
    out_neg = _tensor(fn(x, -1), "argmax_over_dim")
    assert out_neg.shape == (2, 3) and torch.equal(out_neg.to(torch.int64), x.argmax(dim=-1)), (
        f"argmax_over_dim(x, dim=-1) must index the last axis -> shape (2, 3), got "
        f"{tuple(out_neg.shape)}."
    )


def test_argmax_over_dim_indices_select_the_maxima(ex1):
    fn = ex1.fn("argmax_over_dim")
    x = torch.randperm(20).reshape(4, 5).to(torch.float32)
    snap = x.clone()
    idx = _tensor(fn(x, 1), "argmax_over_dim")
    assert not idx.dtype.is_floating_point, (
        f"argmax_over_dim returned floats ({idx.dtype}); positions along an axis are integers."
    )
    idx = idx.to(torch.int64)
    assert int(idx.min()) >= 0 and int(idx.max()) < x.shape[1], (
        f"Every index must lie in [0, {x.shape[1]}) -- it names a position along dim=1 of a "
        f"(4, 5) tensor -- but your indices range over [{int(idx.min())}, {int(idx.max())}]. "
        "Indices that large are the max VALUES, not their positions."
    )
    picked = x.gather(1, idx.unsqueeze(1)).squeeze(1)
    assert torch.allclose(picked, x.max(dim=1).values), (
        f"Gathering x along dim=1 with your indices must reproduce the row maxima.\n"
        f"  picked by your indices: {picked}\n  actual row maxima:      {x.max(dim=1).values}\n"
        "So the indices point somewhere else -- most often at the argMIN, or along the wrong axis."
    )
    _assert_untouched(x, snap, "argmax_over_dim")


# ================================================================== broadcast_add_vector


def test_broadcast_add_vector_adds_along_the_last_dim(ex1):
    fn = ex1.fn("broadcast_add_vector")
    x = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0]])
    v = torch.tensor([10.0, 20.0, 30.0])
    out = _tensor(fn(x, v), "broadcast_add_vector")
    expected = x + v
    hint = ""
    if out.shape == expected.shape and torch.allclose(out, x + v.unsqueeze(1)):
        hint = (
            " You added v DOWN the columns instead: v was reshaped to (3, 1). Broadcasting aligns "
            "dimensions from the RIGHT, so a (D,) vector lines up with the last axis of x on its "
            "own -- no reshaping needed."
        )
    assert out.shape == expected.shape, (
        f"broadcast_add_vector must return x's shape {tuple(x.shape)}, got {tuple(out.shape)}."
        + hint
    )
    assert torch.allclose(out, expected), (
        f"v must be added to every ROW: out[i, j] == x[i, j] + v[j].\n  expected:\n{expected}\n"
        f"  got:\n{out}" + hint
    )


def test_broadcast_add_vector_non_square_shape_and_dtype(ex1):
    fn = ex1.fn("broadcast_add_vector")
    x = torch.randn(4, 3, dtype=torch.float64)
    v = torch.randn(3, dtype=torch.float64)
    out = _tensor(fn(x, v), "broadcast_add_vector")
    assert out.shape == (4, 3), (
        f"Adding a length-3 vector to a (4, 3) tensor must give back (4, 3), got "
        f"{tuple(out.shape)}. Broadcasting never changes x's shape here; a (4, 4) or (3, 3) "
        "result means one operand got transposed or unsqueezed on the wrong side."
    )
    assert out.dtype == torch.float64, (
        f"broadcast_add_vector changed the dtype from float64 to {out.dtype}."
    )
    assert torch.allclose(out, x + v), "The result must be the elementwise sum x[i, j] + v[j]."


def test_broadcast_add_vector_does_not_mutate_its_arguments(ex1):
    fn = ex1.fn("broadcast_add_vector")
    x = torch.zeros(3, 2)
    v = torch.tensor([10.0, 20.0])
    x_snap, v_snap = x.clone(), v.clone()
    out = _tensor(fn(x, v), "broadcast_add_vector")
    _assert_untouched(x, x_snap, "broadcast_add_vector")
    _assert_untouched(v, v_snap, "broadcast_add_vector", what="vector v")
    assert not _same_storage(out, x), (
        "broadcast_add_vector returned a tensor sharing x's memory, i.e. it added in place. "
        "`x += v` / `x.add_(v)` overwrite the caller's tensor; the out-of-place `+` allocates a "
        "fresh result and leaves both inputs alone."
    )


def test_broadcast_add_vector_uses_broadcasting_not_a_loop(ex1):
    fn = ex1.fn("broadcast_add_vector")  # skips while this is still a TODO
    assert fn is not None
    src = ex1.src("broadcast_add_vector")
    assert not _has_python_loop(src), (
        "broadcast_add_vector contains a Python loop (or comprehension), but its docstring asks "
        "for broadcasting. Looping over rows costs one Python-level dispatch per row and is "
        "exactly what broadcasting exists to remove: aligned from the right, a (D,) vector and an "
        "(N, D) tensor combine in a single vectorised op."
    )
