"""Self-checks for ex1, "Vectorization" section (notebook cells 31-41).

    concat_tensors  stack_tensors  repeat_tensor  expand_tensor  cumsum_over_dim
    where_select  one_hot  scatter_add_1d  batched_token_histogram  masked_mean

How to read the outcome of one test:

    PASSED   your implementation satisfies that property
    FAILED   you wrote something, but this property does not hold -- read the message,
             it names the concept you are missing, not the answer
    SKIPPED  still a TODO

Every reference value in this file is computed with an explicit Python loop *inside the
test*. That is deliberate: the loop is the slow, obvious meaning of the operation, and
your job in the notebook is to produce the same numbers without one.
"""

from __future__ import annotations

import ast
import itertools
import textwrap

import pytest
import torch


# --------------------------------------------------------------------------- helpers


def _loops_in(src: str) -> list[str]:
    """Names of Python looping constructs used in `src` (comments/strings excluded).

    A comprehension is a Python loop too, so it is reported as well.
    """
    try:
        tree = ast.parse(textwrap.dedent(src))
    except SyntaxError:  # pragma: no cover - we simply cannot judge broken source
        return []
    found = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.For, ast.AsyncFor)):
            found.append("a `for` loop")
        elif isinstance(node, ast.While):
            found.append("a `while` loop")
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            found.append("a comprehension (still a Python loop!)")
    return found


def _idx(shape) -> list[tuple]:
    """Every index tuple of a tensor with this shape (`[()]` for a 0-d tensor)."""
    return list(itertools.product(*[range(int(s)) for s in shape]))


def _broadcast_bool_to(mask: torch.Tensor, shape) -> torch.Tensor:
    """mask, broadcast up to `shape`, without using any function under test."""
    return mask & torch.ones(tuple(shape), dtype=torch.bool)


def _py_cumsum(x: torch.Tensor, dim: int) -> torch.Tensor:
    """Reference cumulative sum, written the slow way."""
    d = dim % x.dim()
    out = torch.zeros(x.shape, dtype=torch.float64)
    other = [s for i, s in enumerate(x.shape) if i != d]
    for combo in _idx(other):
        run = 0.0
        for j in range(int(x.shape[d])):
            key = list(combo)
            key.insert(d, j)
            run += float(x[tuple(key)])
            out[tuple(key)] = run
    return out


def _py_masked_mean(x: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
    """Reference masked mean: average of the kept entries, 0 when nothing is kept."""
    d = dim % x.dim()
    m = _broadcast_bool_to(mask, x.shape)
    out_shape = [s for i, s in enumerate(x.shape) if i != d]
    out = torch.zeros(out_shape, dtype=torch.float64)
    for combo in _idx(out_shape):
        total, kept = 0.0, 0
        for j in range(int(x.shape[d])):
            key = list(combo)
            key.insert(d, j)
            if bool(m[tuple(key)]):
                total += float(x[tuple(key)])
                kept += 1
        out[combo] = total / kept if kept else 0.0
    return out


def _fmt(t: torch.Tensor) -> str:
    return f"shape={tuple(t.shape)} dtype={t.dtype} device={t.device}"


# ============================================================ concat_tensors


def test_concat_tensors_keeps_rank(ex1):
    f = ex1.fn("concat_tensors")
    a, b = torch.zeros(2, 3), torch.zeros(1, 3)
    out = f([a, b], dim=0)
    assert out.dim() == 2, (
        f"concat along an EXISTING dim must not change the rank: two 2-D inputs -> a 2-D "
        f"output of shape (3, 3), but you returned {_fmt(out)}. A rank of 3 means you "
        f"stacked (created a new axis) instead of concatenating."
    )
    assert tuple(out.shape) == (3, 3), (
        f"concatenating (2,3) and (1,3) along dim=0 grows dim 0 to 2+1=3 and leaves the "
        f"other dims alone -> (3, 3); you returned shape {tuple(out.shape)}."
    )


def test_concat_tensors_values_along_each_dim(ex1):
    f = ex1.fn("concat_tensors")
    a = torch.arange(6.0).reshape(2, 3)
    b = torch.arange(100.0, 106.0).reshape(2, 3)

    out0 = f([a, b], dim=0)
    assert tuple(out0.shape) == (4, 3), f"dim=0: expected shape (4, 3), got {tuple(out0.shape)}"
    for i, j in _idx((2, 3)):
        assert float(out0[i, j]) == float(a[i, j]), "the first tensor must come first along dim=0"
        assert float(out0[2 + i, j]) == float(b[i, j]), "the second tensor must follow the first along dim=0"

    out1 = f([a, b], dim=1)
    assert tuple(out1.shape) == (2, 6), (
        f"dim=1 concatenates side by side: (2,3)+(2,3) -> (2, 6), got {tuple(out1.shape)}. "
        f"Did you ignore the `dim` argument and always concatenate along 0?"
    )
    for i, j in _idx((2, 3)):
        assert float(out1[i, j]) == float(a[i, j])
        assert float(out1[i, 3 + j]) == float(b[i, j])


def test_concat_tensors_negative_dim(ex1):
    f = ex1.fn("concat_tensors")
    a, b = torch.randn(2, 3), torch.randn(2, 4)
    out = f([a, b], dim=-1)
    assert tuple(out.shape) == (2, 7), (
        f"dim=-1 means 'the last dimension' -- torch accepts negative dims directly, so do not "
        f"normalise them by hand. Expected (2, 7), got {tuple(out.shape)}."
    )


def test_concat_tensors_allocates_new_memory(ex1):
    f = ex1.fn("concat_tensors")
    a, b = torch.zeros(2, 2), torch.ones(2, 2)
    out = f([a, b], dim=0)
    out[0, 0] = 42.0
    assert float(a[0, 0]) == 0.0, (
        "the docstring says concatenation ALWAYS allocates new memory: writing into the "
        "result must not reach back into the inputs. Yours shares storage with `a`."
    )
    a[1, 1] = -7.0
    assert float(out[1, 1]) != -7.0, (
        "writing into an input afterwards changed your result, so the result is a view over "
        "the inputs. Concatenation copies."
    )


def test_concat_tensors_preserves_dtype_and_handles_noncontiguous(ex1):
    f = ex1.fn("concat_tensors")
    a = torch.randn(2, 3, dtype=torch.float64)
    b = torch.randn(4, 2, dtype=torch.float64).t()  # (2, 4), non-contiguous
    assert not b.is_contiguous(), "test setup"
    out = f([a, b], dim=1)
    assert out.dtype == torch.float64, (
        f"a concat of float64 tensors is float64; you returned {out.dtype}. Never cast a dtype "
        f"you were not asked to change."
    )
    assert tuple(out.shape) == (2, 7), f"expected (2, 7), got {tuple(out.shape)}"
    for i, j in _idx((2, 4)):
        assert float(out[i, 3 + j]) == float(b[i, j]), (
            "a non-contiguous input (here a transpose) must still be concatenated correctly -- "
            "torch handles the strides for you as long as you do not fiddle with raw storage."
        )


# ============================================================ stack_tensors


def test_stack_tensors_adds_a_new_dim(ex1):
    f = ex1.fn("stack_tensors")
    a, b = torch.zeros(2, 3), torch.ones(2, 3)
    out = f([a, b], dim=0)
    assert out.dim() == 3, (
        f"stack CREATES a new axis: two (2,3) tensors -> a 3-D result of shape (2, 2, 3). "
        f"You returned {_fmt(out)}; rank 2 means you concatenated along an existing dim instead."
    )
    assert tuple(out.shape) == (2, 2, 3), f"expected (2, 2, 3), got {tuple(out.shape)}"


def test_stack_tensors_values(ex1):
    f = ex1.fn("stack_tensors")
    ts = [torch.arange(6.0).reshape(2, 3), torch.arange(10.0, 16.0).reshape(2, 3)]
    out = f(ts, dim=0)
    for k, t in enumerate(ts):
        for i, j in _idx((2, 3)):
            assert float(out[k, i, j]) == float(t[i, j]), (
                f"out[{k}] must be exactly the {k}-th input tensor when stacking along dim=0."
            )


def test_stack_tensors_dim_argument_places_the_new_axis(ex1):
    f = ex1.fn("stack_tensors")
    ts = [torch.randn(2, 3), torch.randn(2, 3), torch.randn(2, 3)]
    out = f(ts, dim=1)
    assert tuple(out.shape) == (2, 3, 3), (
        f"`dim` says WHERE the new axis goes: stacking three (2,3) tensors at dim=1 gives "
        f"(2, 3, 3) with the new axis in the middle, not {tuple(out.shape)}."
    )
    for k, t in enumerate(ts):
        for i, j in _idx((2, 3)):
            assert float(out[i, k, j]) == float(t[i, j]), "out[:, k, :] must be the k-th input"


def test_stack_tensors_negative_dim(ex1):
    f = ex1.fn("stack_tensors")
    ts = [torch.randn(2, 3), torch.randn(2, 3)]
    out = f(ts, dim=-1)
    assert tuple(out.shape) == (2, 3, 2), (
        f"dim=-1 puts the new axis last: (2,3) x2 -> (2, 3, 2), got {tuple(out.shape)}."
    )
    for k, t in enumerate(ts):
        for i, j in _idx((2, 3)):
            assert float(out[i, j, k]) == float(t[i, j])


def test_stack_tensors_does_not_alias_inputs(ex1):
    f = ex1.fn("stack_tensors")
    a, b = torch.zeros(2, 2), torch.zeros(2, 2)
    out = f([a, b], dim=0)
    out[0, 0, 0] = 5.0
    assert float(a[0, 0]) == 0.0, (
        "stacking copies the data into a fresh tensor; writing into the result must not "
        "modify the inputs."
    )


# ============================================================ repeat_tensor


def test_repeat_tensor_shape(ex1):
    f = ex1.fn("repeat_tensor")
    x = torch.arange(6.0).reshape(2, 3)
    out = f(x, (2, 3))
    assert tuple(out.shape) == (4, 9), (
        f"each entry of `repeats` MULTIPLIES the corresponding dimension: (2,3) repeated "
        f"(2,3) times -> (2*2, 3*3) = (4, 9), got {tuple(out.shape)}. If you got (2,3) back, "
        f"you expanded/broadcast instead of repeating."
    )


def test_repeat_tensor_tiles_the_values(ex1):
    f = ex1.fn("repeat_tensor")
    x = torch.arange(6.0).reshape(2, 3)
    out = f(x, (2, 3))
    for i, j in _idx((4, 9)):
        assert float(out[i, j]) == float(x[i % 2, j % 3]), (
            f"out[{i},{j}] should be the tile of x at (({i} mod 2), ({j} mod 3)). Repeating "
            f"lays the whole tensor down again and again; it does not interleave elements."
        )


def test_repeat_tensor_returns_independent_storage(ex1):
    f = ex1.fn("repeat_tensor")
    x = torch.zeros(1, 3)
    out = f(x, (4, 1))
    assert tuple(out.shape) == (4, 3), f"expected (4, 3), got {tuple(out.shape)}"
    out[0, 0] = 9.0
    assert float(x[0, 0]) == 0.0, (
        "repeat COPIES: the result has its own storage, so writing into it must leave the "
        "input alone. Yours is a view -- that is what `expand` gives you, not `repeat`."
    )
    assert float(out[1, 0]) == 0.0, (
        "the copies are independent of each other: changing row 0 of a repeated tensor must "
        "not change row 1. Shared rows are the tell-tale sign of a stride-0 broadcast view."
    )
    x[0, 1] = -3.0
    assert float(out[0, 1]) == 0.0, (
        "changing the input after the call changed your result, so no copy was made."
    )


def test_repeat_tensor_3d_and_dtype(ex1):
    f = ex1.fn("repeat_tensor")
    x = torch.randn(2, 1, 3, dtype=torch.float64)
    out = f(x, (1, 4, 2))
    assert tuple(out.shape) == (2, 4, 6), (
        f"a `repeats` entry of 1 leaves that dimension untouched: (2,1,3) with (1,4,2) -> "
        f"(2, 4, 6), got {tuple(out.shape)}."
    )
    assert out.dtype == torch.float64, f"dtype must survive the repeat; got {out.dtype}"
    for b, t, d in _idx((2, 4, 6)):
        assert float(out[b, t, d]) == float(x[b, 0, d % 3])


# ============================================================ expand_tensor


def test_expand_tensor_shape(ex1):
    f = ex1.fn("expand_tensor")
    x = torch.arange(3.0).reshape(1, 3)
    out = f(x, 4, 3)
    assert tuple(out.shape) == (4, 3), (
        f"expanding the size-1 dim 0 to 4 gives (4, 3), got {tuple(out.shape)}. Note the "
        f"argument is the FINAL size, not a repetition count."
    )
    for i, j in _idx((4, 3)):
        assert float(out[i, j]) == float(x[0, j]), "every expanded row is the same original row"


def test_expand_tensor_minus_one_keeps_a_dim(ex1):
    f = ex1.fn("expand_tensor")
    x = torch.arange(3.0).reshape(1, 3)
    out = f(x, 4, -1)
    assert tuple(out.shape) == (4, 3), (
        f"-1 in `sizes` means 'keep this dimension as it is' (the docstring says so), so "
        f"(1,3) -> (4, 3); you returned {tuple(out.shape)}. Whatever you call underneath has "
        f"to accept -1 -- not every broadcasting helper in torch does."
    )


def test_expand_tensor_is_a_view_not_a_copy(ex1):
    f = ex1.fn("expand_tensor")
    x = torch.arange(3.0).reshape(1, 3)
    out = f(x, 4, -1)
    assert out.stride(0) == 0, (
        f"expand must NOT copy: the expanded dimension gets stride 0, so all 4 'rows' point at "
        f"the same 3 floats. You returned strides {out.stride()}, i.e. real memory per row -- "
        f"that is what repeat does."
    )
    assert out.data_ptr() == x.data_ptr(), (
        "an expanded tensor is a view: it must share the input's storage (same data_ptr)."
    )


def test_expand_tensor_reflects_writes_to_the_input(ex1):
    f = ex1.fn("expand_tensor")
    x = torch.zeros(1, 3)
    out = f(x, 4, -1)
    x[0, 2] = 7.0
    assert float(out[3, 2]) == 7.0, (
        "because expand only re-strides the existing storage, updating the input must be "
        "visible through the expanded view. Yours took a snapshot, so it copied."
    )


def test_expand_tensor_3d_middle_dim(ex1):
    f = ex1.fn("expand_tensor")
    x = torch.randn(2, 1, 4)
    out = f(x, -1, 5, -1)
    assert tuple(out.shape) == (2, 5, 4), (
        f"expanding only the middle (size-1) dim: (2,1,4) -> (2, 5, 4), got {tuple(out.shape)}."
    )
    assert out.stride(1) == 0, (
        f"the expanded middle dim must have stride 0 (no data copied); got {out.stride()}."
    )
    for b, t, d in _idx((2, 5, 4)):
        assert float(out[b, t, d]) == float(x[b, 0, d])


# ============================================================ cumsum_over_dim


def test_cumsum_over_dim_default_dim_is_0(ex1):
    f = ex1.fn("cumsum_over_dim")
    x = torch.randn(4, 3, dtype=torch.float64)
    out = f(x)  # no dim passed -> the signature's default of 0
    ref = _py_cumsum(x, 0)
    assert tuple(out.shape) == tuple(x.shape), (
        f"a cumulative sum reduces nothing: the output keeps the input shape "
        f"{tuple(x.shape)}, got {tuple(out.shape)}. Did you call a plain sum?"
    )
    assert torch.allclose(out.double(), ref, atol=1e-9), (
        "with no `dim` given the default of 0 applies: out[i] must be the running total of "
        "rows 0..i. Compare your first two rows with x[0] and x[0]+x[1]."
    )


def test_cumsum_over_dim_along_last_dim_of_3d(ex1):
    f = ex1.fn("cumsum_over_dim")
    x = torch.randn(2, 3, 4, dtype=torch.float64)
    out = f(x, dim=-1)
    assert torch.allclose(out.double(), _py_cumsum(x, -1), atol=1e-9), (
        "cumsum along dim=-1 accumulates within each row of the last axis. Passing a negative "
        "dim straight through to torch is fine; accumulating along the wrong axis is not."
    )
    out1 = f(x, dim=1)
    assert torch.allclose(out1.double(), _py_cumsum(x, 1), atol=1e-9), (
        "cumsum along dim=1 accumulates over the middle axis -- check you forward `dim` "
        "instead of hard-coding an axis."
    )


def test_cumsum_over_dim_preserves_dtype(ex1):
    f = ex1.fn("cumsum_over_dim")
    xi = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int64)
    out = f(xi, dim=1)
    assert out.dtype == torch.int64, (
        f"an integer tensor accumulates to integers; you returned {out.dtype}. Do not convert "
        f"to float 'just in case' -- functions here keep the dtype they were given."
    )
    assert [int(v) for v in out[0]] == [1, 3, 6], f"expected [1, 3, 6] in row 0, got {out[0].tolist()}"


def test_cumsum_over_dim_does_not_modify_input(ex1):
    f = ex1.fn("cumsum_over_dim")
    x = torch.randn(3, 4)
    before = x.clone()
    f(x, dim=1)
    assert torch.equal(x, before), (
        "this is an out-of-place operation: the caller's tensor must be bit-identical "
        "afterwards. A trailing underscore in torch (`cumsum_`) means 'modify in place' -- "
        "that is not what is asked for here."
    )


# ============================================================ where_select


def test_where_select_picks_a_where_true(ex1):
    f = ex1.fn("where_select")
    a = torch.full((2, 3), 1.0)
    b = torch.full((2, 3), -1.0)
    mask = torch.tensor([[True, False, True], [False, True, False]])
    out = f(mask, a, b)
    assert tuple(out.shape) == (2, 3), f"expected (2, 3), got {tuple(out.shape)}"
    for i, j in _idx((2, 3)):
        want = 1.0 if bool(mask[i, j]) else -1.0
        assert float(out[i, j]) == want, (
            f"at [{i},{j}] the mask is {bool(mask[i, j])}, so the answer is "
            f"{'a' if bool(mask[i, j]) else 'b'} = {want}, but you returned {float(out[i, j])}. "
            f"Mask True selects `a` -- check the order of your arguments."
        )


def test_where_select_broadcasts_a_lower_rank_mask(ex1):
    f = ex1.fn("where_select")
    a = torch.arange(12.0).reshape(3, 4)
    b = -torch.arange(12.0).reshape(3, 4)
    mask = torch.tensor([True, False, False, True])  # shape (4,), broadcasts over rows
    out = f(mask, a, b)
    assert tuple(out.shape) == (3, 4), (
        f"a mask of shape (4,) broadcasts across the rows of a (3,4) tensor -- the result is "
        f"still (3, 4), got {tuple(out.shape)}."
    )
    for i, j in _idx((3, 4)):
        want = float(a[i, j]) if bool(mask[j]) else float(b[i, j])
        assert float(out[i, j]) == want, (
            "the same 4-element mask applies to every row; broadcasting aligns shapes from "
            "the RIGHT, so do not reshape it by hand."
        )


def test_where_select_broadcasts_a_column_mask(ex1):
    f = ex1.fn("where_select")
    a = torch.ones(3, 4)
    b = torch.zeros(3, 4)
    mask = torch.tensor([[True], [False], [True]])  # (3, 1)
    out = f(mask, a, b)
    assert tuple(out.shape) == (3, 4), f"expected (3, 4), got {tuple(out.shape)}"
    for i, j in _idx((3, 4)):
        want = 1.0 if bool(mask[i, 0]) else 0.0
        assert float(out[i, j]) == want, (
            "a (3,1) mask selects whole rows; a size-1 dim broadcasts against anything."
        )


def test_where_select_does_not_modify_inputs(ex1):
    f = ex1.fn("where_select")
    a, b = torch.randn(2, 3), torch.randn(2, 3)
    mask = torch.tensor([[True, False, True], [False, True, False]])
    a0, b0, m0 = a.clone(), b.clone(), mask.clone()
    f(mask, a, b)
    assert torch.equal(a, a0) and torch.equal(b, b0), (
        "selection is out-of-place: neither `a` nor `b` may be overwritten. An in-place fill "
        "on `a` would be a silent bug for the caller."
    )
    assert torch.equal(mask, m0), "the mask must not be modified either"


def test_where_select_preserves_dtype(ex1):
    f = ex1.fn("where_select")
    a = torch.randn(2, 3, dtype=torch.float64)
    b = torch.randn(2, 3, dtype=torch.float64)
    mask = torch.zeros(2, 3, dtype=torch.bool)
    out = f(mask, a, b)
    assert out.dtype == torch.float64, (
        f"selecting between two float64 tensors gives float64, not {out.dtype}."
    )
    assert torch.equal(out, b), "an all-False mask must return `b` everywhere"


# ============================================================ one_hot


def test_one_hot_shape_1d(ex1):
    f = ex1.fn("one_hot")
    idx = torch.tensor([0, 2, 1, 2])
    out = f(idx, 3)
    assert tuple(out.shape) == (4, 3), (
        f"the class axis is APPENDED: indices of shape (4,) with num_classes=3 -> (4, 3), "
        f"got {tuple(out.shape)}. A (3, 4) result means you built it transposed."
    )


def test_one_hot_values(ex1):
    f = ex1.fn("one_hot")
    idx = torch.tensor([0, 2, 1, 2])
    before = idx.clone()
    out = f(idx, 3)
    for i in range(4):
        c = int(idx[i])
        for k in range(3):
            want = 1 if k == c else 0
            assert float(out[i, k]) == want, (
                f"row {i} encodes class {c}: it must be 1 at position {c} and 0 everywhere "
                f"else, but out[{i},{k}] == {float(out[i, k])}."
            )
    assert torch.equal(idx, before), "one_hot must not modify the index tensor it was given"


def test_one_hot_arbitrary_leading_shape(ex1):
    f = ex1.fn("one_hot")
    idx = torch.randint(0, 5, (2, 3, 4))
    out = f(idx, 5)
    assert tuple(out.shape) == (2, 3, 4, 5), (
        f"'must work for arbitrary leading shape': (2,3,4) indices -> (2, 3, 4, 5), got "
        f"{tuple(out.shape)}. Flattening to 2-D and never restoring the leading dims is the "
        f"usual cause."
    )
    for b, t, d in _idx((2, 3, 4)):
        c = int(idx[b, t, d])
        assert float(out[b, t, d, c]) == 1.0, f"out[{b},{t},{d}] must be hot at class {c}"
        assert float(out[b, t, d].sum()) == 1.0, "exactly one entry per row may be 1"


def test_one_hot_scalar_index(ex1):
    f = ex1.fn("one_hot")
    out = f(torch.tensor(2), 4)
    assert tuple(out.shape) == (4,), (
        f"a 0-d index tensor has an empty leading shape, so the result is just (4,), got "
        f"{tuple(out.shape)}. 'Arbitrary leading shape' includes 'no leading dims at all' -- "
        f"an implementation that assumes at least one dimension trips here."
    )
    assert [float(v) for v in out] == [0.0, 0.0, 1.0, 0.0], f"got {out.tolist()}"


def test_one_hot_honours_dtype_argument(ex1):
    f = ex1.fn("one_hot")
    idx = torch.tensor([0, 1])
    for dt in (torch.float32, torch.float64, torch.int32, torch.bool):
        out = f(idx, 2, dtype=dt)
        assert out.dtype == dt, (
            f"you were handed dtype={dt}, so the result must have that dtype; you returned "
            f"{out.dtype}. Downstream code multiplies these encodings with float activations, "
            f"which is why the argument exists."
        )
    out = f(idx, 2, dtype=torch.float32)
    assert out.device == idx.device, (
        f"the encoding belongs on the same device as the indices ({idx.device}), got {out.device}."
    )


def test_one_hot_no_python_loops(ex1):
    ex1.fn("one_hot")  # skip while it is still a TODO
    loops = _loops_in(ex1.src("one_hot"))
    assert not loops, (
        f"the docstring forbids Python loops, but one_hot contains {', '.join(sorted(set(loops)))}. "
        f"Build the whole encoding with one broadcasting/indexing expression instead -- think "
        f"about comparing each index against a vector of all class ids, or about writing 1s into "
        f"a zero tensor at the right positions."
    )


# ============================================================ scatter_add_1d


def test_scatter_add_1d_shape_and_untouched_positions(ex1):
    f = ex1.fn("scatter_add_1d")
    values = torch.tensor([1.0, 2.0])
    indices = torch.tensor([0, 3])
    out = f(values, indices, 5)
    assert tuple(out.shape) == (5,), (
        f"the output length is `size` ({5}), not the length of `values`; got {tuple(out.shape)}."
    )
    assert [float(v) for v in out] == [1.0, 0.0, 0.0, 2.0, 0.0], (
        f"positions no index points at stay 0. Expected [1, 0, 0, 2, 0], got {out.tolist()}."
    )


def test_scatter_add_1d_accumulates_repeated_indices(ex1):
    f = ex1.fn("scatter_add_1d")
    values = torch.tensor([1.0, 10.0, 100.0])
    indices = torch.tensor([0, 0, 2])
    out = f(values, indices, 3)
    assert float(out[0]) == 11.0, (
        f"index 0 appears twice, so its contributions must be ADDED: 1 + 10 = 11, but you got "
        f"{float(out[0])}. A plain assignment (or a scatter that overwrites) keeps only the "
        f"last value -- the whole point of this function is accumulation."
    )
    assert [float(v) for v in out] == [11.0, 0.0, 100.0], f"expected [11, 0, 100], got {out.tolist()}"


def test_scatter_add_1d_matches_loop_reference(ex1):
    f = ex1.fn("scatter_add_1d")
    size = 6
    values = torch.randn(20, dtype=torch.float64)
    indices = torch.randint(0, size, (20,))
    ref = [0.0] * size
    for v, i in zip(values.tolist(), indices.tolist()):
        ref[i] += v
    out = f(values, indices, size)
    assert torch.allclose(out.double(), torch.tensor(ref, dtype=torch.float64), atol=1e-9), (
        f"your result differs from the obvious loop `out[indices[n]] += values[n]`.\n"
        f"  got      {out.tolist()}\n  expected {ref}"
    )


def test_scatter_add_1d_preserves_dtype_and_device(ex1):
    f = ex1.fn("scatter_add_1d")
    indices = torch.tensor([0, 0, 1])
    for dt in (torch.float64, torch.int64, torch.float32):
        values = torch.ones(3, dtype=dt)
        out = f(values, indices, 2)
        assert out.dtype == dt, (
            f"the docstring says the output has the SAME dtype and device as `values`: with "
            f"{dt} values you returned {out.dtype}. Counting helpers in torch often hand back "
            f"int64 or float64 regardless of the input -- cast back if you use one."
        )
        assert out.device == values.device, f"device must match `values` ({values.device}), got {out.device}"
        assert [float(v) for v in out] == [2.0, 1.0], f"expected [2, 1] for dtype {dt}, got {out.tolist()}"


def test_scatter_add_1d_empty_input(ex1):
    f = ex1.fn("scatter_add_1d")
    out = f(torch.zeros(0), torch.zeros(0, dtype=torch.long), 4)
    assert tuple(out.shape) == (4,), (
        f"with nothing to scatter the answer is still a zero vector of length `size`: expected "
        f"(4,), got {tuple(out.shape)}. Allocate the output from `size`, never from the data."
    )
    assert float(out.abs().sum()) == 0.0, f"expected all zeros, got {out.tolist()}"


def test_scatter_add_1d_does_not_modify_inputs(ex1):
    f = ex1.fn("scatter_add_1d")
    values = torch.tensor([1.0, 2.0, 3.0])
    indices = torch.tensor([0, 1, 1])
    v0, i0 = values.clone(), indices.clone()
    f(values, indices, 3)
    assert torch.equal(values, v0), (
        "accumulate into a NEW zero tensor; the caller's `values` must come back untouched "
        "(an in-place `..._` call on `values` is the trap here)."
    )
    assert torch.equal(indices, i0), "`indices` must not be modified either"


def test_scatter_add_1d_no_python_loops(ex1):
    ex1.fn("scatter_add_1d")
    loops = _loops_in(ex1.src("scatter_add_1d"))
    assert not loops, (
        f"the docstring forbids Python loops, but scatter_add_1d contains "
        f"{', '.join(sorted(set(loops)))}. torch has dedicated ops that add a batch of values "
        f"into a tensor at a batch of positions, accumulating duplicates for you -- look for "
        f"the family of 'scatter'/'index' accumulation methods."
    )


# ============================================================ batched_token_histogram


def test_batched_token_histogram_shape(ex1):
    f = ex1.fn("batched_token_histogram")
    tokens = torch.randint(0, 4, (3, 7))
    out = f(tokens, 6)
    assert tuple(out.shape) == (3, 6), (
        f"one row of counts per batch item, one column per vocabulary entry: (B, vocab_size) "
        f"= (3, 6), got {tuple(out.shape)}. Note vocab_size (6) is bigger than the largest "
        f"token seen (3) -- size the output from vocab_size, not from the data."
    )


def test_batched_token_histogram_counts(ex1):
    f = ex1.fn("batched_token_histogram")
    tokens = torch.tensor([[0, 0, 1], [2, 2, 2]])
    out = f(tokens, 4)
    ref = [[2, 1, 0, 0], [0, 0, 3, 0]]
    got = [[float(v) for v in row] for row in out]
    assert got == [[float(v) for v in row] for row in ref], (
        f"counts[b, v] is how often token v occurs in row b.\n  got      {got}\n  expected {ref}\n"
        f"Rows must stay separate -- a single global histogram gives every row the same counts."
    )


def test_batched_token_histogram_matches_loop_reference(ex1):
    f = ex1.fn("batched_token_histogram")
    B, T, V = 4, 9, 5
    tokens = torch.randint(0, V, (B, T))
    ref = [[0] * V for _ in range(B)]
    for b in range(B):
        for t in range(T):
            ref[b][int(tokens[b, t])] += 1
    out = f(tokens, V)
    got = [[int(v) for v in row] for row in out]
    assert got == ref, f"\n  got      {got}\n  expected {ref}"
    for b in range(B):
        assert sum(got[b]) == T, (
            f"every token in row {b} must be counted exactly once, so the row must sum to "
            f"T={T}; yours sums to {sum(got[b])}."
        )


def test_batched_token_histogram_does_not_modify_tokens(ex1):
    f = ex1.fn("batched_token_histogram")
    tokens = torch.randint(0, 3, (2, 5))
    before = tokens.clone()
    out = f(tokens, 3)
    assert torch.equal(tokens, before), "the token tensor is read-only input; do not modify it"
    assert out.device == tokens.device, f"counts belong on the tokens' device ({tokens.device})"


def test_batched_token_histogram_no_python_loops(ex1):
    ex1.fn("batched_token_histogram")
    loops = _loops_in(ex1.src("batched_token_histogram"))
    assert not loops, (
        f"the docstring forbids Python loops over B or T, but batched_token_histogram contains "
        f"{', '.join(sorted(set(loops)))}. Two vectorised routes exist: turn the tokens into "
        f"one-hot encodings and reduce over T, or accumulate ones into a (B, vocab_size) buffer "
        f"along the vocabulary axis in one call."
    )


# ============================================================ masked_mean


def test_masked_mean_shape(ex1):
    f = ex1.fn("masked_mean")
    x = torch.randn(2, 3, 4)
    mask = torch.ones(2, 3, 4, dtype=torch.bool)
    out = f(x, mask, dim=1)
    assert tuple(out.shape) == (2, 4), (
        f"'same shape as x.mean(dim=dim)': reducing dim 1 of (2,3,4) gives (2, 4), got "
        f"{tuple(out.shape)}. A (2,1,4) result means you left keepdim=True on."
    )
    ref = _py_masked_mean(x, mask, 1)
    assert torch.allclose(out.double(), ref, atol=1e-6), (
        "with an all-True mask the result must be the ordinary mean over that dim."
    )


def test_masked_mean_values(ex1):
    f = ex1.fn("masked_mean")
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]])
    mask = torch.tensor([[True, True, False, False], [False, True, True, True]])
    out = f(x, mask, dim=1)
    assert torch.allclose(out.double(), torch.tensor([1.5, 30.0], dtype=torch.float64), atol=1e-6), (
        f"average only the kept entries and divide by HOW MANY were kept: row 0 -> (1+2)/2 = "
        f"1.5, row 1 -> (20+30+40)/3 = 30. You returned {out.tolist()}. Dividing by the full "
        f"length of the dim (4) is the classic slip."
    )


def test_masked_mean_ignores_masked_values(ex1):
    f = ex1.fn("masked_mean")
    x = torch.tensor([[1.0, 3.0, 1e30, 1e30]])
    mask = torch.tensor([[True, True, False, False]])
    out = f(x, mask, dim=1)
    assert torch.isfinite(out).all(), (
        f"masked-out positions often hold padding garbage; they must not leak into the sum. "
        f"You returned {out.tolist()}."
    )
    assert torch.allclose(out.double(), torch.tensor([2.0], dtype=torch.float64), atol=1e-6), (
        f"expected (1+3)/2 = 2.0 -- the two huge masked entries must be excluded -- got "
        f"{out.tolist()}."
    )


def test_masked_mean_all_false_gives_zero_not_nan(ex1):
    f = ex1.fn("masked_mean")
    x = torch.randn(3, 4)
    mask = torch.tensor(
        [[True, False, True, False], [False, False, False, False], [True, True, True, True]]
    )
    out = f(x, mask, dim=1)
    assert torch.isfinite(out).all(), (
        f"row 1 keeps nothing, so the count is 0 and a plain division produces nan/inf. The "
        f"docstring asks you to define that case as 0. You returned {out.tolist()}. Clamp the "
        f"denominator to a minimum of 1 (or select 0 afterwards) instead of dividing by 0."
    )
    assert float(out[1]) == 0.0, f"the all-masked row must be exactly 0.0, got {float(out[1])}"
    ref = _py_masked_mean(x, mask, 1)
    assert torch.allclose(out.double(), ref, atol=1e-6), "the other rows must still be correct"


def test_masked_mean_broadcastable_lower_rank_mask(ex1):
    f = ex1.fn("masked_mean")
    x = torch.randn(2, 3, 4)
    mask = torch.tensor([[True, False, True, True], [False, False, False, False], [True, True, False, True]])
    assert tuple(mask.shape) == (3, 4), "test setup"
    out = f(x, mask, dim=1)
    assert tuple(out.shape) == (2, 4), (
        f"a (3,4) mask broadcasts against a (2,3,4) x, so reducing dim 1 still gives (2, 4); "
        f"got {tuple(out.shape)}."
    )
    ref = _py_masked_mean(x, mask, 1)
    assert torch.allclose(out.double(), ref, atol=1e-6), (
        "count the kept entries AFTER broadcasting the mask to x's shape. Summing the raw "
        "(3,4) mask along dim=1 counts the wrong axis and silently gives wrong denominators."
    )


def test_masked_mean_negative_dim(ex1):
    f = ex1.fn("masked_mean")
    x = torch.randn(2, 3, 4)
    mask = torch.rand(2, 3, 4) > 0.5
    out = f(x, mask, dim=-1)
    assert tuple(out.shape) == (2, 3), (
        f"dim=-1 reduces the last axis: (2,3,4) -> (2, 3), got {tuple(out.shape)}. Negative "
        f"dims can be handed to torch as-is."
    )
    assert torch.allclose(out.double(), _py_masked_mean(x, mask, -1), atol=1e-6)


def test_masked_mean_does_not_modify_inputs(ex1):
    f = ex1.fn("masked_mean")
    x = torch.randn(2, 4)
    mask = torch.tensor([[True, False, True, True], [False, True, False, False]])
    x0, m0 = x.clone(), mask.clone()
    f(x, mask, dim=1)
    assert torch.equal(x, x0), (
        "zeroing out the masked entries must happen on a copy: `masked_fill_` (with the "
        "underscore) destroys the caller's tensor. Use the out-of-place form."
    )
    assert torch.equal(mask, m0), "the mask must not be modified either"
