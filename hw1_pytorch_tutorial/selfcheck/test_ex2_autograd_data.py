"""Self-checks for ex2, part 1: autograd + dataloading (notebook cells 2-13).

Covered symbols
    grad_with_autograd_grad, grad_with_backward, grad_wrt_multiple_inputs,
    TensorPairDataset, NextTokenDataset, RandomCropSequenceDataset,
    pad_1d_sequences, collate_next_token_batch, make_dataloader

Reading a result
    PASSED   the documented contract holds
    FAILED   it runs, but it breaks the contract -- the message names the concept
    SKIPPED  still a TODO

Conventions these tests enforce, straight from the markdown cells:
    * f(x) = sum(x^2)              -> df/dx = 2x
    * f(a, b) = sum(a^2 + a*b)     -> df/da = 2a + b, df/db = a
    * padding_mask[b, t] == True   iff t >= lengths[b]   ("True means padding")
    * attention_mask               == logical NOT of padding_mask
Everything here runs on CPU with synthetic tensors: no downloads, no training.
"""

from __future__ import annotations

import ast

import pytest
import torch
from torch.utils.data import DataLoader

# --------------------------------------------------------------------------
# helpers (used by the tests, never by you)
# --------------------------------------------------------------------------


def _calls_backward(source: str) -> bool:
    """Does this source *actually call* .backward()?

    Parsed with ast on purpose: the docstring you were given contains the text
    ".backward()", and a plain substring search would flag every student.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    return any(
        isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "backward"
        for n in ast.walk(tree)
    )


def _uses_python_random(source: str) -> bool:
    """Does this source import or reference Python's `random` module?"""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(a.name == "random" or a.name.startswith("random.") for a in node.names):
                return True
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] == "random":
                return True
        elif isinstance(node, ast.Name) and node.id == "random":
            return True
    return False


def _find_window_start(row: torch.Tensor, window: torch.Tensor) -> int | None:
    """Index s with row[s:s+len(window)] == window, or None. Test-side loop; fine here."""
    n, k = int(row.numel()), int(window.numel())
    for s in range(n - k + 1):
        if torch.equal(row[s : s + k], window):
            return s
    return None


def _expected_padding_mask(lengths: list[int], t_max: int) -> torch.Tensor:
    return torch.tensor([[t >= L for t in range(t_max)] for L in lengths], dtype=torch.bool)


def _unpack_padded(out):
    """Pull (tokens, lengths, padding_mask) off whatever pad_1d_sequences returned."""
    for attr in ("tokens", "lengths", "padding_mask"):
        assert hasattr(out, attr), (
            f"pad_1d_sequences must return a PaddedBatch(tokens, lengths, padding_mask); "
            f"what you returned has no `.{attr}`. Build and return the dataclass that is "
            f"defined right above the function."
        )
    return out.tokens, out.lengths, out.padding_mask


def _get_dict(out, key: str, who: str):
    assert isinstance(out, dict), (
        f"{who} must return a dict of tensors, got {type(out).__name__}. "
        f"The keys are part of the contract: input_ids, target_ids, attention_mask, padding_mask."
    )
    assert key in out, f"{who} is missing the key '{key}'. Required keys: input_ids, target_ids, attention_mask, padding_mask."
    return out[key]


class _RangeDataset:
    """Tiny fake dataset: item i is the 0-dim tensor i. Nothing to download."""

    def __init__(self, n: int):
        self.n = n

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> torch.Tensor:
        return torch.tensor(i)


# ==========================================================================
# grad_with_autograd_grad
# ==========================================================================


def test_grad_with_autograd_grad_values(ex2):
    fn = ex2.fn("grad_with_autograd_grad")
    x = torch.tensor([[-2.0, 0.5, 3.0], [1.5, -4.0, 0.25]])
    before = x.clone()
    g = fn(x)
    assert isinstance(g, torch.Tensor), (
        f"return the gradient tensor itself, not {type(g).__name__}. "
        "torch.autograd.grad returns a TUPLE (one entry per input) -- unpack it."
    )
    assert g.shape == before.shape, (
        f"df/dx has the same shape as x: expected {tuple(before.shape)}, got {tuple(g.shape)}. "
        "If you got a scalar you returned the value of f, not its gradient."
    )
    assert torch.allclose(g, 2 * before), (
        "f(x) = sum(x^2), so df/dx = 2x elementwise. You returned something else "
        f"(first row expected {(2 * before)[0].tolist()}, got {g[0].tolist()}). "
        "Check that you square x, sum to a SCALAR, and differentiate that scalar."
    )


def test_grad_with_autograd_grad_input_need_not_require_grad(ex2):
    fn = ex2.fn("grad_with_autograd_grad")
    x = torch.randn(4, 5)
    assert not x.requires_grad  # the situation the docstring warns about
    g = fn(x)
    assert torch.allclose(g, 2 * x.detach()), (
        "the docstring says: don't assume x already requires grad. A plain tensor from "
        "torch.randn does not, so autograd has no graph to differentiate until you make "
        "x a graph leaf inside the function."
    )


def test_grad_with_autograd_grad_accepts_input_that_already_requires_grad(ex2):
    fn = ex2.fn("grad_with_autograd_grad")
    x = torch.randn(3, 2, requires_grad=True)
    g = fn(x)
    assert torch.allclose(g, 2 * x.detach()), (
        "the function must also work when the caller already passed a tensor with "
        "requires_grad=True -- both entry paths have to end in the same gradient."
    )


def test_grad_with_autograd_grad_does_not_populate_x_grad(ex2):
    fn = ex2.fn("grad_with_autograd_grad")
    x = torch.randn(3, 3)
    assert x.grad is None
    fn(x)
    assert x.grad is None, (
        "torch.autograd.grad RETURNS the gradient; unlike .backward() it must not write "
        "into x.grad. Finding a value in the caller's x.grad means a .backward() call "
        "sneaked in (or you assigned x.grad yourself)."
    )


def test_grad_with_autograd_grad_does_not_use_backward(ex2):
    ex2.fn("grad_with_autograd_grad")  # skip while it is still a TODO
    src = ex2.src("grad_with_autograd_grad")
    assert not _calls_backward(src), (
        "this one is the torch.autograd.grad exercise: the docstring forbids .backward(). "
        "The point is to feel the difference -- grad() hands you df/dx, backward() posts it "
        "into the leaves' .grad. (Mentioning .backward in a comment is fine; calling it is not.)"
    )


def test_grad_with_autograd_grad_result_is_detached(ex2):
    fn = ex2.fn("grad_with_autograd_grad")
    g = fn(torch.randn(2, 3))
    assert not g.requires_grad, (
        "the returned gradient should be plain data, not a node in a new graph. "
        "create_graph=True is only for second-order derivatives and keeps the graph alive."
    )


def test_grad_with_autograd_grad_preserves_dtype_and_shape(ex2):
    fn = ex2.fn("grad_with_autograd_grad")
    x = torch.randn(2, 3, 4, dtype=torch.float64)
    g = fn(x)
    assert g.shape == (2, 3, 4), f"gradients mirror the input shape; expected (2, 3, 4), got {tuple(g.shape)}"
    assert g.dtype == torch.float64, (
        f"expected dtype float64 (the dtype of the tensor you were handed) but got {g.dtype} -- "
        "don't hard-code float32 anywhere; derive everything from x."
    )


def test_grad_with_autograd_grad_leaves_input_values_unchanged(ex2):
    fn = ex2.fn("grad_with_autograd_grad")
    x = torch.randn(3, 4)
    before = x.clone()
    fn(x)
    assert torch.equal(x, before), (
        "computing a gradient must not modify the input values. An in-place op such as "
        "x.pow_(2) or x.mul_(2) rewrote the caller's tensor."
    )


def test_grad_with_autograd_grad_non_contiguous_input(ex2):
    fn = ex2.fn("grad_with_autograd_grad")
    x = torch.randn(4, 6)[:, ::2]
    assert not x.is_contiguous()
    g = fn(x)
    assert g.shape == (4, 3), (
        f"a non-contiguous view is still a perfectly good input: expected shape (4, 3), got {tuple(g.shape)}"
    )
    assert torch.allclose(g, 2 * x.clone()), "df/dx = 2x also for a strided (non-contiguous) input"


def test_grad_with_autograd_grad_scalar_input(ex2):
    fn = ex2.fn("grad_with_autograd_grad")
    x = torch.tensor(3.0)
    g = fn(x)
    assert g.shape == x.shape, (
        f"a 0-dim input has a 0-dim gradient; expected shape {tuple(x.shape)}, got {tuple(g.shape)}. "
        "Nothing in the code should assume x is 2-D."
    )
    assert torch.allclose(g, torch.tensor(6.0)), "d/dx of x^2 at x=3 is 6"


# ==========================================================================
# grad_with_backward
# ==========================================================================


def test_grad_with_backward_values(ex2):
    fn = ex2.fn("grad_with_backward")
    x = torch.tensor([[-2.0, 0.5, 3.0], [1.5, -4.0, 0.25]])
    before = x.clone()
    g = fn(x)
    assert isinstance(g, torch.Tensor), (
        f"return the gradient tensor, not {type(g).__name__}. .backward() returns None -- "
        "the gradient lands in the .grad of the leaf you differentiated."
    )
    assert g.shape == before.shape, f"expected shape {tuple(before.shape)}, got {tuple(g.shape)}"
    assert torch.allclose(g, 2 * before), (
        "f(x) = sum(x^2), so df/dx = 2x. Getting zeros usually means you read .grad before "
        "backward() ran, or you zeroed it in place after grabbing a reference to it."
    )
    assert torch.equal(x, before), "the input values must come back unchanged"


def test_grad_with_backward_no_accumulation_across_calls(ex2):
    """The headline test of this section: .backward() ADDS into .grad."""
    fn = ex2.fn("grad_with_backward")
    x = torch.tensor([[1.0, -2.0, 0.5]])
    expected = 2 * x.clone()

    g1 = fn(x)
    g1_snapshot = g1.clone()
    g2 = fn(x)

    assert torch.allclose(g2, expected), (
        "calling the function a second time on the same tensor gave a different (typically "
        f"doubled) gradient: expected {expected.tolist()}, got {g2.tolist()}. .backward() "
        "ACCUMULATES into .grad -- it adds, it does not overwrite. Either differentiate a "
        "fresh leaf of your own (x.detach().requires_grad_(True)) or clear .grad before "
        "backward. This is the same bug as forgetting optimizer.zero_grad() in a training loop."
    )
    assert torch.allclose(g1, g2), (
        "two identical calls must return identical gradients -- the function is leaking state "
        "between calls through x.grad."
    )
    assert torch.allclose(g1, g1_snapshot), (
        "the tensor returned by the FIRST call changed value during the second call: you "
        "returned x.grad itself and later mutated it in place (x.grad.zero_()). Return a "
        "tensor the caller owns, e.g. a clone."
    )


def test_grad_with_backward_leaves_caller_grad_clean(ex2):
    fn = ex2.fn("grad_with_backward")
    x = torch.randn(3, 3)
    assert x.grad is None
    fn(x)
    assert x.grad is None or bool(torch.all(x.grad == 0)), (
        "you left your gradient sitting in the caller's x.grad. The caller handed you a plain "
        "tensor and gets it back carrying state, so their next backward() would accumulate on "
        "top of yours. Work on a detached leaf of your own, or clear .grad before you return."
    )


def test_grad_with_backward_ignores_stale_grad(ex2):
    fn = ex2.fn("grad_with_backward")
    x = torch.randn(2, 3, requires_grad=True)
    x.grad = torch.full_like(x, 100.0)  # as if some earlier step had run
    g = fn(x)
    assert torch.allclose(g, 2 * x.detach()), (
        "x arrived with a stale gradient in .grad and it ended up added to your answer "
        "(expect 2x, you returned roughly 100 + 2x). backward() accumulates, so reset .grad "
        "first -- or differentiate a detached leaf that has no history at all."
    )


def test_grad_with_backward_input_need_not_require_grad(ex2):
    fn = ex2.fn("grad_with_backward")
    x = torch.randn(4, 2)
    assert not x.requires_grad
    g = fn(x)
    assert torch.allclose(g, 2 * x.detach()), (
        "a plain tensor has requires_grad=False and no graph, so backward() has nothing to "
        "traverse until you make it (or a copy of it) a graph leaf inside the function."
    )


def test_grad_with_backward_result_is_detached(ex2):
    fn = ex2.fn("grad_with_backward")
    g = fn(torch.randn(2, 2))
    assert not g.requires_grad, (
        "the value in .grad is data, not part of the graph; the returned gradient should not "
        "require grad (and should have no grad_fn)."
    )
    assert g.grad_fn is None, "the returned gradient should not carry a grad_fn"


def test_grad_with_backward_preserves_dtype_and_shape(ex2):
    fn = ex2.fn("grad_with_backward")
    x = torch.randn(2, 3, 4, dtype=torch.float64)
    g = fn(x)
    assert g.shape == (2, 3, 4), f"expected shape (2, 3, 4), got {tuple(g.shape)}"
    assert g.dtype == torch.float64, (
        f"expected dtype float64 (what you were handed), got {g.dtype} -- nothing here should "
        "hard-code a dtype."
    )


# ==========================================================================
# grad_wrt_multiple_inputs
# ==========================================================================


def test_grad_wrt_multiple_inputs_values(ex2):
    fn = ex2.fn("grad_wrt_multiple_inputs")
    a = torch.tensor([[1.0, -2.0, 0.5], [3.0, 0.0, -1.5]])
    b = torch.tensor([[10.0, 20.0, -30.0], [0.5, -0.25, 4.0]])
    a0, b0 = a.clone(), b.clone()
    try:
        out = fn(a, b)
    except RuntimeError as exc:  # e.g. a @ b on (2,3) x (2,3)
        pytest.fail(
            f"f(a, b) = sum(a^2 + a*b) uses ELEMENTWISE multiplication (a * b), not a matrix "
            f"product; with a and b both (2, 3) a matmul raises: {exc}"
        )
    assert isinstance(out, (tuple, list)) and len(out) == 2, (
        "return the pair (df/da, df/db); torch.autograd.grad already gives you a tuple with "
        "one entry per input you asked about."
    )
    ga, gb = out
    assert torch.allclose(ga, 2 * a0 + b0), (
        "df/da = 2a + b. You returned something else "
        f"(expected first row {(2 * a0 + b0)[0].tolist()}, got {ga[0].tolist()}). "
        "If that looks like `a`, you returned the two gradients in the wrong order."
    )
    assert torch.allclose(gb, a0), (
        "df/db = a, because b only appears in the term a*b. You returned something else "
        f"(expected first row {a0[0].tolist()}, got {gb[0].tolist()})."
    )


def test_grad_wrt_multiple_inputs_shapes_follow_broadcasting(ex2):
    """Gradients must come out of autograd, not out of a hand-derived formula."""
    fn = ex2.fn("grad_wrt_multiple_inputs")
    a = torch.randn(4, 3)
    b = torch.randn(3)  # broadcast across rows
    ga, gb = fn(a.clone(), b.clone())
    assert ga.shape == a.shape, f"df/da always has a's shape: expected {tuple(a.shape)}, got {tuple(ga.shape)}"
    assert gb.shape == b.shape, (
        f"df/db always has b's shape: expected {tuple(b.shape)}, got {tuple(gb.shape)}. When an "
        "input is broadcast, autograd sums the gradient back down to the original shape for you "
        "-- you only get that for free if the numbers really came from torch.autograd.grad."
    )
    assert torch.allclose(ga, 2 * a + b), "df/da = 2a + b (b broadcast over the rows)"
    assert torch.allclose(gb, a.sum(0)), "df/db sums a over the broadcast dimension"


def test_grad_wrt_multiple_inputs_inputs_need_not_require_grad(ex2):
    fn = ex2.fn("grad_wrt_multiple_inputs")
    a, b = torch.randn(2, 2), torch.randn(2, 2)
    assert not a.requires_grad and not b.requires_grad
    ga, gb = fn(a, b)
    assert torch.allclose(ga, 2 * a.detach() + b.detach()), (
        "the docstring says: ensure BOTH a and b require grad inside the function. A tensor "
        "that is not part of the graph contributes no gradient."
    )
    assert torch.allclose(gb, a.detach()), "same for b -- if b never required grad you cannot get df/db"


def test_grad_wrt_multiple_inputs_does_not_populate_dot_grad(ex2):
    fn = ex2.fn("grad_wrt_multiple_inputs")
    a, b = torch.randn(2, 3), torch.randn(2, 3)
    fn(a, b)
    assert a.grad is None and b.grad is None, (
        "torch.autograd.grad hands the gradients back to you and leaves .grad alone; the "
        "caller's tensors should come back exactly as they were handed over."
    )


def test_grad_wrt_multiple_inputs_does_not_use_backward(ex2):
    ex2.fn("grad_wrt_multiple_inputs")  # skip while it is still a TODO
    src = ex2.src("grad_wrt_multiple_inputs")
    assert not _calls_backward(src), (
        "the docstring asks for torch.autograd.grad here. It takes a sequence of inputs and "
        "returns one gradient per input in the same order -- no .grad bookkeeping needed."
    )


def test_grad_wrt_multiple_inputs_results_are_detached(ex2):
    fn = ex2.fn("grad_wrt_multiple_inputs")
    ga, gb = fn(torch.randn(2, 2), torch.randn(2, 2))
    assert not ga.requires_grad and not gb.requires_grad, (
        "both returned gradients should be plain data; create_graph=True is only needed for "
        "second-order derivatives."
    )


def test_grad_wrt_multiple_inputs_leaves_inputs_unchanged(ex2):
    fn = ex2.fn("grad_wrt_multiple_inputs")
    a, b = torch.randn(3, 3), torch.randn(3, 3)
    a0, b0 = a.clone(), b.clone()
    fn(a, b)
    assert torch.equal(a, a0) and torch.equal(b, b0), (
        "computing gradients must not rewrite the caller's tensors -- avoid in-place ops on a and b."
    )


# ==========================================================================
# TensorPairDataset
# ==========================================================================


def test_TensorPairDataset_len_is_number_of_samples(ex2):
    cls = ex2.cls("TensorPairDataset")
    x, y = torch.randn(7, 3, 4), torch.randn(7, 2)
    ds = cls(x, y)
    assert len(ds) == 7, (
        f"len(dataset) is the NUMBER OF SAMPLES, i.e. x.shape[0] = 7, got {len(ds)}. "
        "(x.numel() or len(x.shape) are the two classic slips here.)"
    )


def test_TensorPairDataset_getitem_returns_the_pair(ex2):
    cls = ex2.cls("TensorPairDataset")
    x, y = torch.randn(5, 3), torch.randn(5, 2)
    ds = cls(x, y)
    item = ds[2]
    assert isinstance(item, (tuple, list)) and len(item) == 2, (
        f"__getitem__ returns one sample as a pair (x[i], y[i]); got {type(item).__name__} "
        f"of length {len(item) if hasattr(item, '__len__') else 'n/a'}."
    )
    xi, yi = item
    assert torch.equal(xi, x[2]) and torch.equal(yi, y[2]), (
        "item i must be x[i] and y[i] -- the same index into both tensors. Mismatched rows "
        "here silently trains a model on shuffled labels."
    )


def test_TensorPairDataset_getitem_drops_the_batch_dim(ex2):
    cls = ex2.cls("TensorPairDataset")
    x, y = torch.randn(5, 3, 4), torch.randn(5, 2)
    ds = cls(x, y)
    xi, yi = ds[0]
    assert xi.shape == (3, 4), (
        f"a single sample has the per-sample shape (3, 4), got {tuple(xi.shape)}. Indexing with "
        "x[i] removes the leading N; slicing with x[i:i+1] would keep it."
    )
    assert yi.shape == (2,), f"same for y: expected (2,), got {tuple(yi.shape)}"


def test_TensorPairDataset_scalar_targets_and_dtypes(ex2):
    cls = ex2.cls("TensorPairDataset")
    x = torch.randn(6, 3, dtype=torch.float64)
    y = torch.randint(0, 4, (6,))  # class labels, one scalar per sample
    ds = cls(x, y)
    xi, yi = ds[4]
    assert xi.dtype == torch.float64 and yi.dtype == y.dtype, (
        f"dtypes belong to the data, not to the dataset: expected (float64, {y.dtype}), "
        f"got ({xi.dtype}, {yi.dtype}). Don't cast in __getitem__."
    )
    assert yi.dim() == 0 and int(yi) == int(y[4]), (
        f"with y of shape (N,), item i is the 0-dim label y[i]; got shape {tuple(yi.shape)}."
    )


def test_TensorPairDataset_first_and_last_index(ex2):
    cls = ex2.cls("TensorPairDataset")
    x, y = torch.arange(8).float().unsqueeze(1), torch.arange(8).float()
    ds = cls(x, y)
    assert torch.equal(ds[0][0], x[0]), "index 0 must be the first row"
    assert torch.equal(ds[len(ds) - 1][0], x[7]), (
        "index len(ds)-1 must be the last row -- an off-by-one in __len__ makes the DataLoader "
        "either skip the last sample or run off the end."
    )


def test_TensorPairDataset_works_with_a_dataloader(ex2):
    cls = ex2.cls("TensorPairDataset")
    x, y = torch.randn(6, 3), torch.randn(6)
    dl = DataLoader(cls(x, y), batch_size=2, shuffle=False, num_workers=0)
    batches = list(dl)
    assert len(batches) == 3, f"6 samples at batch_size=2 is 3 batches, got {len(batches)}"
    bx, by = batches[0]
    assert bx.shape == (2, 3) and by.shape == (2,), (
        f"the default collate stacks your items along a NEW batch dim; got {tuple(bx.shape)} and "
        f"{tuple(by.shape)}. If these look wrong, __getitem__ is returning batched slices instead "
        "of single samples."
    )


# ==========================================================================
# NextTokenDataset
# ==========================================================================


def test_NextTokenDataset_len_is_number_of_rows(ex2):
    cls = ex2.cls("NextTokenDataset")
    tokens = torch.arange(5 * 9).reshape(5, 9)
    ds = cls(tokens)
    assert len(ds) == 5, (
        f"one item per SEQUENCE: len is tokens.shape[0] = 5, got {len(ds)}. (T-1 or N*(T-1) "
        "means you are counting positions, not sequences.)"
    )


def test_NextTokenDataset_item_is_1d_of_length_T_minus_1(ex2):
    cls = ex2.cls("NextTokenDataset")
    tokens = torch.arange(4 * 7).reshape(4, 7)
    ds = cls(tokens)
    item = ds[1]
    assert isinstance(item, (tuple, list)) and len(item) == 2, (
        "each item is the pair (input_ids, target_ids)."
    )
    inp, tgt = item
    assert inp.dim() == 1 and tgt.dim() == 1, (
        f"each returned tensor is 1-D (one sequence), got shapes {tuple(inp.shape)} and "
        f"{tuple(tgt.shape)}. Indexing the row first (tokens[idx]) keeps it 1-D; slicing "
        "tokens[idx:idx+1, :-1] would leave a stray leading dim."
    )
    assert inp.shape == (6,) and tgt.shape == (6,), (
        f"shifting by one costs exactly one position: T-1 = 6, got {tuple(inp.shape)} and "
        f"{tuple(tgt.shape)}."
    )


def test_NextTokenDataset_item_values_are_shifted_by_one(ex2):
    cls = ex2.cls("NextTokenDataset")
    tokens = torch.arange(3 * 6).reshape(3, 6)  # every value distinct
    ds = cls(tokens)
    inp, tgt = ds[2]
    assert torch.equal(inp, tokens[2, :-1]), (
        f"input_ids for item i is tokens[i, :-1]; expected {tokens[2, :-1].tolist()}, got "
        f"{inp.tolist()}. A wrong row index or a shift in the wrong direction shows up here."
    )
    assert torch.equal(tgt, tokens[2, 1:]), (
        f"target_ids for item i is tokens[i, 1:] -- each target is the NEXT token after the "
        f"matching input; expected {tokens[2, 1:].tolist()}, got {tgt.tolist()}. If input and "
        "target are identical, the model would learn to copy."
    )


def test_NextTokenDataset_keeps_integer_dtype(ex2):
    cls = ex2.cls("NextTokenDataset")
    tokens = torch.randint(0, 50, (3, 8), dtype=torch.long)
    inp, tgt = cls(tokens)[0]
    assert inp.dtype == tokens.dtype and tgt.dtype == tokens.dtype, (
        f"token ids stay integers (they index an embedding table): expected {tokens.dtype}, got "
        f"({inp.dtype}, {tgt.dtype}). A .float() here fails later inside nn.Embedding / cross-entropy."
    )
    inp32, _ = cls(tokens.to(torch.int32))[0]
    assert not inp32.is_floating_point(), (
        f"an integer input must stay integral; got {inp32.dtype}."
    )


def test_NextTokenDataset_works_with_a_dataloader(ex2):
    cls = ex2.cls("NextTokenDataset")
    tokens = torch.arange(6 * 5).reshape(6, 5)
    dl = DataLoader(cls(tokens), batch_size=3, shuffle=False, num_workers=0)
    inp, tgt = next(iter(dl))
    assert inp.shape == (3, 4) and tgt.shape == (3, 4), (
        f"the default collate turns 3 items of shape (4,) into (3, 4); got {tuple(inp.shape)} "
        f"and {tuple(tgt.shape)}."
    )


# ==========================================================================
# RandomCropSequenceDataset
# ==========================================================================

_CROP_N, _CROP_T, _CROP_L = 6, 64, 8


def _crop_tokens():
    return torch.arange(_CROP_N * _CROP_T).reshape(_CROP_N, _CROP_T)


def test_RandomCropSequenceDataset_len_is_number_of_rows(ex2):
    cls = ex2.cls("RandomCropSequenceDataset")
    ds = cls(_crop_tokens(), _CROP_L, seed=0)
    assert len(ds) == _CROP_N, (
        f"one item per row of tokens: expected {_CROP_N}, got {len(ds)}. The number of possible "
        "crops is not the length -- each __getitem__ draws a fresh one."
    )


def test_RandomCropSequenceDataset_item_shape_and_dtype(ex2):
    cls = ex2.cls("RandomCropSequenceDataset")
    tokens = _crop_tokens()
    item = cls(tokens, _CROP_L)[0]  # seed=None must work too
    assert isinstance(item, torch.Tensor), (
        f"__getitem__ returns the crop tensor itself (not a tuple); got {type(item).__name__}."
    )
    assert item.shape == (_CROP_L,), (
        f"every crop is exactly crop_len long and 1-D: expected ({_CROP_L},), got {tuple(item.shape)}. "
        "A short last crop means the start index was allowed to run past T_total - crop_len."
    )
    assert item.dtype == tokens.dtype, f"slicing preserves dtype: expected {tokens.dtype}, got {item.dtype}"


def test_RandomCropSequenceDataset_crop_is_a_real_window_of_its_row(ex2):
    cls = ex2.cls("RandomCropSequenceDataset")
    tokens = _crop_tokens()  # all values distinct, so a match pins down the row and the start
    ds = cls(tokens, _CROP_L, seed=0)
    for idx in range(_CROP_N):
        crop = ds[idx]
        s = _find_window_start(tokens[idx], crop)
        assert s is not None, (
            f"the crop returned for item {idx} is not a contiguous slice tokens[{idx}, s:s+L] of "
            f"row {idx}: got {crop.tolist()}. Check that you index the requested ROW (idx) and "
            "then take one contiguous slice -- not random independent positions, and not a "
            "random row."
        )
        assert 0 <= s <= _CROP_T - _CROP_L, f"start index {s} is out of the valid range"


def test_RandomCropSequenceDataset_same_seed_is_reproducible(ex2):
    cls = ex2.cls("RandomCropSequenceDataset")
    tokens = _crop_tokens()
    ds_a = cls(tokens, _CROP_L, seed=1234)
    ds_b = cls(tokens, _CROP_L, seed=1234)
    got_a = [ds_a[i] for _ in range(2) for i in range(_CROP_N)]
    got_b = [ds_b[i] for _ in range(2) for i in range(_CROP_N)]
    assert all(torch.equal(x, y) for x, y in zip(got_a, got_b)), (
        "two datasets built with the same seed and read in the same order must produce exactly "
        "the same crops. Keep your own torch.Generator on the instance and seed it in __init__, "
        "then pass generator=... to the sampling call -- torch's global RNG is shared with the "
        "rest of the program and gives you no reproducibility."
    )


def test_RandomCropSequenceDataset_start_index_actually_varies(ex2):
    cls = ex2.cls("RandomCropSequenceDataset")
    tokens = _crop_tokens()
    ds = cls(tokens, _CROP_L, seed=7)
    starts = {_find_window_start(tokens[i], ds[i]) for _ in range(3) for i in range(_CROP_N)}
    assert len(starts) > 1, (
        f"every crop started at the same offset {starts}. The point of this dataset is a fresh "
        "random start per __getitem__ (that is the data augmentation); a constant start such as "
        "0 or T_total - crop_len makes every epoch identical."
    )


def test_RandomCropSequenceDataset_crop_len_equal_to_row_length(ex2):
    cls = ex2.cls("RandomCropSequenceDataset")
    tokens = torch.arange(3 * 5).reshape(3, 5)
    try:
        item = cls(tokens, 5, seed=0)[1]
    except NotImplementedError:  # still a TODO -> let conftest turn it into a skip
        raise
    except Exception as exc:  # noqa: BLE001 - the message is the lesson
        pytest.fail(
            f"crop_len == T_total is legal: there is exactly one valid start (s = 0), but this "
            f"raised {type(exc).__name__}: {exc}. The number of valid starts is "
            "T_total - crop_len + 1, so the high end of your sampling range is off by one."
        )
    assert torch.equal(item, tokens[1]), (
        f"when crop_len equals the row length the only possible crop is the whole row; got {item.tolist()}"
    )


def test_RandomCropSequenceDataset_does_not_use_python_random(ex2):
    ex2.cls("RandomCropSequenceDataset")  # skip while it is still a TODO
    src = ex2.src("RandomCropSequenceDataset")
    assert not _uses_python_random(src), (
        "the docstring bans Python's `random` module: it is a separate global RNG, so it ignores "
        "torch.manual_seed, and it is re-seeded per DataLoader worker in a way you don't control. "
        "Draw the start index with torch, from your own torch.Generator."
    )


def test_RandomCropSequenceDataset_does_not_mutate_tokens(ex2):
    cls = ex2.cls("RandomCropSequenceDataset")
    tokens = _crop_tokens()
    before = tokens.clone()
    ds = cls(tokens, _CROP_L, seed=0)
    for i in range(_CROP_N):
        ds[i]
    assert torch.equal(tokens, before), "reading crops must not modify the source token tensor"


# ==========================================================================
# pad_1d_sequences
# ==========================================================================


def test_pad_1d_sequences_shapes_and_padding_values(ex2):
    fn = ex2.fn("pad_1d_sequences")
    seqs = [torch.tensor([1, 2, 3, 4, 5]), torch.tensor([9, 8]), torch.tensor([4, 4, 4, 4, 4, 4, 4])]
    lengths = [5, 2, 7]
    tokens, _, _ = _unpack_padded(fn(seqs, pad_value=-1))
    assert tokens.shape == (3, 7), (
        f"the padded batch is (B, T_max) = (3, 7), got {tuple(tokens.shape)}. T_max is the LONGEST "
        "sequence in this batch (batches are padded to their own max, not to a global constant)."
    )
    for b, L in enumerate(lengths):
        assert torch.equal(tokens[b, :L], seqs[b].to(tokens.dtype)), (
            f"row {b} must start with the real tokens {seqs[b].tolist()}, got {tokens[b].tolist()}. "
            "Pad on the RIGHT: real tokens first, filler after."
        )
        assert bool(torch.all(tokens[b, L:] == -1)), (
            f"row {b} must be filled with pad_value (-1 here) after position {L}, got "
            f"{tokens[b].tolist()}. pad_value is an argument -- don't hard-code 0."
        )


def test_pad_1d_sequences_lengths(ex2):
    fn = ex2.fn("pad_1d_sequences")
    seqs = [torch.tensor([1, 2, 3, 4, 5]), torch.tensor([9, 8]), torch.tensor([4] * 7)]
    _, lengths, _ = _unpack_padded(fn(seqs))
    assert lengths.shape == (3,), f"lengths is one number per sequence: expected (3,), got {tuple(lengths.shape)}"
    assert lengths.tolist() == [5, 2, 7], (
        f"lengths holds the TRUE (pre-padding) length of each sequence; expected [5, 2, 7], got "
        f"{lengths.tolist()}. T_max for every row means you measured after padding."
    )
    assert lengths.dtype == torch.long, (
        f"lengths is documented as a LongTensor, got {lengths.dtype}."
    )


def test_pad_1d_sequences_padding_mask_convention(ex2):
    fn = ex2.fn("pad_1d_sequences")
    seqs = [torch.tensor([1, 2, 3, 4, 5]), torch.tensor([9, 8]), torch.tensor([4] * 7)]
    expected = _expected_padding_mask([5, 2, 7], 7)
    _, _, mask = _unpack_padded(fn(seqs))
    assert mask.shape == (3, 7), f"padding_mask is (B, T_max) = (3, 7), got {tuple(mask.shape)}"
    assert torch.equal(mask.bool(), expected), (
        "wrong mask. The convention in this exercise's markdown is padding_mask[b, t] == True iff "
        f"t >= lengths[b] -- True MEANS PADDING. Expected row 1 to be {expected[1].tolist()}, got "
        f"{mask[1].tolist()}. If yours is the exact opposite you have the convention inverted "
        "(that is attention_mask)."
    )


def test_pad_1d_sequences_mask_is_positional_not_value_based(ex2):
    """A real token that happens to equal pad_value is still a real token."""
    fn = ex2.fn("pad_1d_sequences")
    seqs = [torch.tensor([7, 7, 7]), torch.tensor([1, 2])]
    _, _, mask = _unpack_padded(fn(seqs, pad_value=7))
    expected = _expected_padding_mask([3, 2], 3)
    assert torch.equal(mask.bool(), expected), (
        "the mask must be derived from the LENGTHS (t >= lengths[b]), not from comparing tokens "
        f"to pad_value: here the real token 7 equals pad_value, and `tokens == pad_value` marks "
        f"genuine tokens as padding. Expected {expected.tolist()}, got {mask.tolist()}."
    )


def test_pad_1d_sequences_casts_tokens_to_long(ex2):
    fn = ex2.fn("pad_1d_sequences")
    seqs = [torch.tensor([1, 2, 3], dtype=torch.int32), torch.tensor([4], dtype=torch.int32)]
    tokens, _, _ = _unpack_padded(fn(seqs))
    assert tokens.dtype == torch.long, (
        f"the docstring says tokens must come out as dtype long (cast if needed), got {tokens.dtype}. "
        "nn.Embedding and cross-entropy targets both insist on int64."
    )


def test_pad_1d_sequences_mask_dtype_is_bool(ex2):
    fn = ex2.fn("pad_1d_sequences")
    _, _, mask = _unpack_padded(fn([torch.tensor([1, 2]), torch.tensor([3])]))
    assert mask.dtype == torch.bool, (
        f"padding_mask is documented as a BoolTensor, got {mask.dtype}. Boolean masks are what "
        "masked_fill_ and attention expect; a float 0/1 mask silently does the wrong thing there."
    )


def test_pad_1d_sequences_returns_a_padded_batch(ex2):
    fn = ex2.fn("pad_1d_sequences")
    out = fn([torch.tensor([1, 2]), torch.tensor([3])])
    padded_batch = ex2.raw("PaddedBatch")
    assert padded_batch is None or isinstance(out, padded_batch), (
        f"return the PaddedBatch dataclass defined just above the function, got {type(out).__name__}. "
        "Named fields are what make the call site readable downstream."
    )


def test_pad_1d_sequences_all_same_length(ex2):
    fn = ex2.fn("pad_1d_sequences")
    seqs = [torch.tensor([1, 2, 3]), torch.tensor([4, 5, 6])]
    tokens, lengths, mask = _unpack_padded(fn(seqs, pad_value=-1))
    assert tokens.shape == (2, 3), f"nothing to pad here: expected (2, 3), got {tuple(tokens.shape)}"
    assert lengths.tolist() == [3, 3]
    assert not bool(mask.any()), (
        f"when no sequence needed padding the mask must be all False, got {mask.tolist()}. An "
        "all-True mask means the convention is inverted."
    )


def test_pad_1d_sequences_handles_empty_sequence(ex2):
    fn = ex2.fn("pad_1d_sequences")
    seqs = [torch.tensor([1, 2, 3]), torch.tensor([], dtype=torch.long)]
    tokens, lengths, mask = _unpack_padded(fn(seqs, pad_value=-1))
    assert tokens.shape == (2, 3), f"T_max still comes from the longest sequence: expected (2, 3), got {tuple(tokens.shape)}"
    assert lengths.tolist() == [3, 0], f"an empty sequence has length 0, got {lengths.tolist()}"
    assert bool(torch.all(mask[1])), (
        f"a length-0 row is padding all the way across, got {mask[1].tolist()} -- the rule "
        "t >= lengths[b] handles this case on its own if you write it as a comparison."
    )


def test_pad_1d_sequences_does_not_mutate_inputs(ex2):
    fn = ex2.fn("pad_1d_sequences")
    seqs = [torch.tensor([1, 2, 3, 4]), torch.tensor([5, 6])]
    before = [s.clone() for s in seqs]
    fn(seqs, pad_value=-1)
    assert all(torch.equal(s, b) for s, b in zip(seqs, before)), (
        "the caller's sequences must come back untouched -- build a new padded tensor and copy "
        "into it rather than resizing or writing into the inputs."
    )


# ==========================================================================
# collate_next_token_batch
# ==========================================================================


def _ragged_next_token_batch():
    """Three (input_ids, target_ids) pairs of lengths 4, 1, 3."""
    rows = [torch.tensor([11, 12, 13, 14]), torch.tensor([21]), torch.tensor([31, 32, 33])]
    tgts = [torch.tensor([12, 13, 14, 15]), torch.tensor([22]), torch.tensor([32, 33, 34])]
    return list(zip(rows, tgts)), [4, 1, 3]


def test_collate_next_token_batch_keys_and_shapes(ex2):
    fn = ex2.fn("collate_next_token_batch")
    batch, lengths = _ragged_next_token_batch()
    out = fn(batch)
    for key in ("input_ids", "target_ids", "attention_mask", "padding_mask"):
        got = _get_dict(out, key, "collate_next_token_batch")
        assert got.shape == (3, 4), (
            f"'{key}' must be (B, T_max) = (3, 4), got {tuple(got.shape)}. Every entry of the dict "
            "is padded to the SAME T_max so the four line up position by position."
        )


def test_collate_next_token_batch_pads_inputs_and_targets(ex2):
    fn = ex2.fn("collate_next_token_batch")
    batch, lengths = _ragged_next_token_batch()
    out = fn(batch, pad_value=-1)
    inp = _get_dict(out, "input_ids", "collate_next_token_batch")
    tgt = _get_dict(out, "target_ids", "collate_next_token_batch")
    for b, L in enumerate(lengths):
        assert torch.equal(inp[b, :L], batch[b][0].to(inp.dtype)), (
            f"input_ids row {b} must start with the item's own tokens {batch[b][0].tolist()}, got "
            f"{inp[b].tolist()}"
        )
        assert torch.equal(tgt[b, :L], batch[b][1].to(tgt.dtype)), (
            f"target_ids row {b} must start with {batch[b][1].tolist()}, got {tgt[b].tolist()} -- "
            "inputs and targets are padded the same way so that position t of one lines up with "
            "position t of the other."
        )
        assert bool(torch.all(inp[b, L:] == -1)) and bool(torch.all(tgt[b, L:] == -1)), (
            f"row {b} must be filled with pad_value (-1 here) beyond position {L}; pad_value is an "
            "argument, so it has to reach both padded tensors."
        )


def test_collate_next_token_batch_padding_mask_convention(ex2):
    fn = ex2.fn("collate_next_token_batch")
    batch, lengths = _ragged_next_token_batch()
    out = fn(batch)
    mask = _get_dict(out, "padding_mask", "collate_next_token_batch")
    expected = _expected_padding_mask(lengths, 4)
    assert torch.equal(mask.bool(), expected), (
        "padding_mask[b, t] == True means 'position t of row b is PADDING' (t >= that item's "
        f"length). Expected {expected.tolist()}, got {mask.tolist()}. An exactly inverted answer "
        "means you built the attention mask here."
    )


def test_collate_next_token_batch_attention_mask_is_the_negation(ex2):
    fn = ex2.fn("collate_next_token_batch")
    batch, lengths = _ragged_next_token_batch()
    out = fn(batch)
    att = _get_dict(out, "attention_mask", "collate_next_token_batch")
    pad = _get_dict(out, "padding_mask", "collate_next_token_batch")
    assert torch.equal(att.bool(), ~pad.bool()), (
        "attention_mask is the logical NOT of padding_mask: True means KEEP this token. Yours is "
        f"not the negation (attention row 1 {att[1].tolist()} vs padding row 1 {pad[1].tolist()}). "
        "Two masks that agree instead of complementing each other is the classic slip."
    )
    expected_keep = ~_expected_padding_mask(lengths, 4)
    assert torch.equal(att.bool(), expected_keep), (
        f"attention_mask should be {expected_keep.tolist()} (True on the real tokens), got {att.tolist()}"
    )


def test_collate_next_token_batch_dtypes(ex2):
    fn = ex2.fn("collate_next_token_batch")
    batch, _ = _ragged_next_token_batch()
    batch = [(i.to(torch.int32), t.to(torch.int32)) for i, t in batch]
    out = fn(batch)
    inp = _get_dict(out, "input_ids", "collate_next_token_batch")
    tgt = _get_dict(out, "target_ids", "collate_next_token_batch")
    assert inp.dtype == torch.long and tgt.dtype == torch.long, (
        f"token ids come out as long, got ({inp.dtype}, {tgt.dtype}) -- nn.Embedding and the "
        "cross-entropy target both require int64."
    )
    for key in ("attention_mask", "padding_mask"):
        got = _get_dict(out, key, "collate_next_token_batch")
        assert got.dtype == torch.bool, (
            f"'{key}' is a boolean mask ('True means ...'), got {got.dtype}. Build it with a "
            "comparison or a logical not, not with arithmetic on 0/1."
        )


def test_collate_next_token_batch_mask_is_positional_not_value_based(ex2):
    fn = ex2.fn("collate_next_token_batch")
    batch = [(torch.tensor([5, 5, 5]), torch.tensor([5, 5, 5])), (torch.tensor([1]), torch.tensor([2]))]
    out = fn(batch, pad_value=5)
    mask = _get_dict(out, "padding_mask", "collate_next_token_batch")
    expected = _expected_padding_mask([3, 1], 3)
    assert torch.equal(mask.bool(), expected), (
        "derive the mask from the sequence lengths, not from `tokens == pad_value`: here 5 is a "
        f"real token AND the pad value, and the value-based version marks real tokens as padding. "
        f"Expected {expected.tolist()}, got {mask.tolist()}."
    )


def test_collate_next_token_batch_uniform_lengths_needs_no_padding(ex2):
    fn = ex2.fn("collate_next_token_batch")
    batch = [(torch.tensor([1, 2, 3]), torch.tensor([2, 3, 4])), (torch.tensor([7, 8, 9]), torch.tensor([8, 9, 0]))]
    out = fn(batch)
    inp = _get_dict(out, "input_ids", "collate_next_token_batch")
    pad = _get_dict(out, "padding_mask", "collate_next_token_batch")
    assert inp.shape == (2, 3), f"equal-length items just stack: expected (2, 3), got {tuple(inp.shape)}"
    assert not bool(pad.any()), f"nothing was padded, so padding_mask must be all False; got {pad.tolist()}"


def test_collate_next_token_batch_does_not_mutate_inputs(ex2):
    fn = ex2.fn("collate_next_token_batch")
    batch, _ = _ragged_next_token_batch()
    before = [(i.clone(), t.clone()) for i, t in batch]
    fn(batch, pad_value=-1)
    assert all(torch.equal(a, c) and torch.equal(b, d) for (a, b), (c, d) in zip(batch, before)), (
        "a collate_fn receives the dataset's own tensors -- copy them into a new padded buffer "
        "instead of writing into them."
    )


# ==========================================================================
# make_dataloader
# ==========================================================================


def test_make_dataloader_returns_a_dataloader(ex2):
    fn = ex2.fn("make_dataloader")
    dl = fn(_RangeDataset(8), batch_size=2, shuffle=False, drop_last=False, collate_fn=None, num_workers=0)
    assert isinstance(dl, DataLoader), (
        f"return a real torch.utils.data.DataLoader, got {type(dl).__name__}. Everything below "
        "(batching, shuffling, workers, collate) is machinery you get for free by constructing one."
    )


def test_make_dataloader_batch_size(ex2):
    fn = ex2.fn("make_dataloader")
    dl = fn(_RangeDataset(8), batch_size=4, shuffle=False, drop_last=False, collate_fn=None, num_workers=0)
    batches = list(dl)
    assert [b.shape[0] for b in batches] == [4, 4], (
        f"8 samples at batch_size=4 gives two batches of 4; got sizes {[b.shape[0] for b in batches]}. "
        "batch_size has to be forwarded to the DataLoader."
    )


def test_make_dataloader_drop_last_false_keeps_the_short_batch(ex2):
    fn = ex2.fn("make_dataloader")
    dl = fn(_RangeDataset(10), batch_size=4, shuffle=False, drop_last=False, collate_fn=None, num_workers=0)
    sizes = [b.shape[0] for b in dl]
    assert sizes == [4, 4, 2], (
        f"with drop_last=False the final short batch is kept: expected [4, 4, 2], got {sizes}."
    )


def test_make_dataloader_drop_last_true_drops_the_short_batch(ex2):
    fn = ex2.fn("make_dataloader")
    dl = fn(_RangeDataset(10), batch_size=4, shuffle=False, drop_last=True, collate_fn=None, num_workers=0)
    sizes = [b.shape[0] for b in dl]
    assert sizes == [4, 4], (
        f"with drop_last=True the incomplete tail batch is dropped: expected [4, 4], got {sizes}. "
        "The flag has to be passed through, not ignored."
    )


def test_make_dataloader_shuffle_false_preserves_order(ex2):
    fn = ex2.fn("make_dataloader")
    dl = fn(_RangeDataset(64), batch_size=8, shuffle=False, drop_last=False, collate_fn=None, num_workers=0)
    order = torch.cat(list(dl))
    assert torch.equal(order, torch.arange(64)), (
        "shuffle=False must walk the dataset in index order (this is what you want for a "
        "validation loader, and for debugging). Yours came back permuted, so shuffle is hard-coded."
    )


def test_make_dataloader_shuffle_true_permutes(ex2):
    fn = ex2.fn("make_dataloader")
    dl = fn(_RangeDataset(64), batch_size=8, shuffle=True, drop_last=False, collate_fn=None, num_workers=0)
    order = torch.cat(list(dl))
    assert torch.equal(order.sort().values, torch.arange(64)), (
        "shuffling reorders the samples but must still visit each one exactly once per epoch; "
        f"got {order.tolist()}."
    )
    assert not torch.equal(order, torch.arange(64)), (
        "with shuffle=True the epoch order must actually change (the RNG is seeded here, so this "
        "is not luck). Yours came out in index order, so the shuffle flag never reached the DataLoader."
    )


def test_make_dataloader_uses_collate_fn(ex2):
    fn = ex2.fn("make_dataloader")

    def collate(items):
        return {"ids": torch.stack(items), "n": len(items), "from_collate": True}

    dl = fn(_RangeDataset(6), batch_size=3, shuffle=False, drop_last=False, collate_fn=collate, num_workers=0)
    batches = list(dl)
    assert all(isinstance(b, dict) and b.get("from_collate") for b in batches), (
        "the collate_fn argument must be handed to the DataLoader: it is what turns a LIST of "
        "items into a batch, and it is the only place variable-length sequences can be padded. "
        f"Got batches of type {type(batches[0]).__name__} instead of your collate's dict."
    )
    assert [b["n"] for b in batches] == [3, 3]
    assert torch.equal(batches[0]["ids"], torch.arange(3))


def test_make_dataloader_default_collate_still_works(ex2):
    fn = ex2.fn("make_dataloader")
    dl = fn(_RangeDataset(4), batch_size=2, shuffle=False, drop_last=False, collate_fn=None, num_workers=0)
    first = next(iter(dl))
    assert isinstance(first, torch.Tensor) and first.shape == (2,), (
        "collate_fn=None must fall back to PyTorch's default collation (stack along a new batch "
        f"dim), got {type(first).__name__}. Pass the argument straight through -- None is a valid value."
    )


def test_make_dataloader_end_to_end_with_padding_collate(ex2):
    """The whole pipeline: Dataset -> collate_fn -> DataLoader."""
    make = ex2.fn("make_dataloader")
    cls = ex2.cls("NextTokenDataset")
    collate = ex2.fn("collate_next_token_batch")

    tokens = torch.arange(6 * 5).reshape(6, 5)
    dl = make(cls(tokens), batch_size=2, shuffle=False, drop_last=False, collate_fn=collate, num_workers=0)
    batches = list(dl)
    assert len(batches) == 3, f"6 sequences at batch_size=2 is 3 batches, got {len(batches)}"
    first = batches[0]
    assert isinstance(first, dict) and "input_ids" in first, (
        f"with your collate_fn each batch is the dict it returns, got {type(first).__name__}"
    )
    assert first["input_ids"].shape == (2, 4), (
        f"two sequences of T-1 = 4 tokens: expected (2, 4), got {tuple(first['input_ids'].shape)}"
    )
    assert torch.equal(first["input_ids"][0], tokens[0, :-1]), (
        "the first batch, unshuffled, must start with the first sequence's inputs"
    )
    assert bool(first["attention_mask"].all()), (
        "these sequences are all the same length, so nothing is padding and attention_mask is all True"
    )
