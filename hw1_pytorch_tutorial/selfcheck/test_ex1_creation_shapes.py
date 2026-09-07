"""ex1 self-check: tensor creation + shape manipulation (notebook cells 1-18).

How to read the result of one test
----------------------------------
    PASSED   this property of your function is correct
    FAILED   you wrote the function, but this property is wrong -> read the message
    SKIPPED  still a TODO

Nothing here tells you *how* to implement anything. Each failure message names the
concept you are missing, so you can go back to the notebook and the torch docs.

Two conventions used a lot below:

* ``torch.device("meta")`` is a real torch device that carries shapes and dtypes but
  no data. We create tensors on it to prove that you forwarded the ``device``
  argument you were handed, without needing a GPU. If your function ignores
  ``device`` the tensor comes back on ``cpu`` and the test fails.
* ``t.data_ptr()`` is the address of the first element. Two tensors sharing it share
  memory, which is how we tell a zero-copy *view* from a *copy*.
"""

from __future__ import annotations

import pytest
import torch

META = torch.device("meta")


def _noncontiguous_2d() -> torch.Tensor:
    """A (4, 3) tensor that is NOT contiguous: the first 3 of 6 columns.

    Its strides are (6, 1): each row is stored contiguously, but there is a gap of
    3 unused elements between one row and the next. No re-striding can turn that
    into a flat (12,) tensor, so it is the honest test case for "view refuses".
    """
    x = torch.arange(24, dtype=torch.float32).reshape(4, 6)[:, :3]
    assert not x.is_contiguous(), "harness bug: expected a non-contiguous tensor"
    return x


def _returned(out, fname: str) -> torch.Tensor:
    """Guard the two failure modes that would otherwise show up as a confusing traceback."""
    assert out is not None, (
        f"{fname} returned None. The last line of your implementation has to be a "
        "`return ...`; computing the right tensor and dropping it on the floor counts "
        "as returning None."
    )
    assert isinstance(out, torch.Tensor), (
        f"{fname} must return a torch.Tensor, you returned {type(out).__name__}. "
        "Keep the data in torch the whole way through - stepping out to Python lists "
        "or numpy loses the dtype, the device and the autograd graph."
    )
    return out


def _sig(t: torch.Tensor) -> str:
    return f"shape={tuple(t.shape)} dtype={t.dtype} device={t.device}"


# ---------------------------------------------------------------- make_tensor


def test_make_tensor_values_and_shape(ex1):
    f = ex1.fn("make_tensor")
    out = _returned(f([[1, 2], [3, 4]]), "make_tensor")
    assert tuple(out.shape) == (2, 2), (
        f"a 2x2 nested list must become a 2x2 tensor, got shape {tuple(out.shape)} - "
        "the nesting of the Python data defines the shape."
    )
    assert torch.equal(out.cpu().to(torch.int64), torch.tensor([[1, 2], [3, 4]])), (
        f"values came back as {out.tolist()}, expected [[1, 2], [3, 4]]."
    )


def test_make_tensor_accepts_tuples_and_1d(ex1):
    f = ex1.fn("make_tensor")
    out1 = f((1.0, 2.0, 3.0))
    assert tuple(out1.shape) == (3,), (
        f"a flat tuple of 3 numbers is 1D data -> shape (3,), got {tuple(out1.shape)}. "
        "The docstring says list/tuple/nested lists must all work."
    )
    out2 = f(((1, 2, 3), (4, 5, 6)))
    assert tuple(out2.shape) == (2, 3), (
        f"a tuple of tuples is still 2D data -> shape (2, 3), got {tuple(out2.shape)}."
    )


def test_make_tensor_default_dtype_is_inferred(ex1):
    f = ex1.fn("make_tensor")
    ints = f([[1, 2], [3, 4]])
    floats = f([[1.0, 2.0]])
    assert ints.dtype == torch.int64, (
        f"with no dtype given, Python ints must infer to torch.int64, got {ints.dtype}. "
        "A creation call that always produces float32 (there is one legacy constructor "
        "that does exactly that) throws away the integer-ness of your data."
    )
    assert floats.dtype == torch.float32, (
        f"with no dtype given, Python floats infer to torch.float32, got {floats.dtype}."
    )


def test_make_tensor_forwards_dtype(ex1):
    f = ex1.fn("make_tensor")
    out = f([[1, 2], [3, 4]], dtype=torch.float64)
    assert out.dtype == torch.float64, (
        f"you were handed dtype=torch.float64 but returned {out.dtype} - the dtype "
        "argument has to reach the creation call, it is not optional decoration."
    )
    assert torch.allclose(out, torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float64)), (
        f"casting to float64 must not change the values, got {out.tolist()}."
    )


def test_make_tensor_forwards_device(ex1):
    f = ex1.fn("make_tensor")
    out = f([[1, 2], [3, 4]], device=META)
    assert out.device.type == "meta", (
        f"you were handed device=meta but the tensor came back on '{out.device}'. "
        "Forward the device you were given; on a real machine this is the difference "
        "between building on CPU and building on the GPU you asked for."
    )


# ----------------------------------------------------------------- make_zeros


def test_make_zeros_shape_and_values(ex1):
    f = ex1.fn("make_zeros")
    out = _returned(f((2, 3)), "make_zeros")
    assert tuple(out.shape) == (2, 3), (
        f"asked for shape (2, 3), got {tuple(out.shape)}."
    )
    assert torch.count_nonzero(out).item() == 0, (
        f"every entry must be zero, got {out.tolist()}."
    )


def test_make_zeros_accepts_list_shape(ex1):
    f = ex1.fn("make_zeros")
    out = f([4, 1, 2])
    assert tuple(out.shape) == (4, 1, 2), (
        f"the signature says Sequence[int], so a list shape must work too; "
        f"asked for [4, 1, 2], got {tuple(out.shape)}."
    )


def test_make_zeros_default_dtype(ex1):
    f = ex1.fn("make_zeros")
    out = f((2, 2))
    assert out.dtype == torch.float32, (
        f"with no dtype given, torch's default floating dtype (float32) is expected, "
        f"got {out.dtype}. Do not hard-code a dtype when none was requested."
    )


def test_make_zeros_forwards_dtype(ex1):
    f = ex1.fn("make_zeros")
    d = f((2, 3), dtype=torch.float64)
    assert d.dtype == torch.float64, (
        f"you were handed dtype=torch.float64 but got {d.dtype} - pass it through."
    )
    i = f((2, 3), dtype=torch.int64)
    assert i.dtype == torch.int64, (
        f"zeros can be integer zeros too: asked for torch.int64, got {i.dtype}."
    )
    assert torch.count_nonzero(i).item() == 0, "integer zeros must still be zeros."


def test_make_zeros_forwards_device(ex1):
    f = ex1.fn("make_zeros")
    out = f((2, 3), device=META)
    assert out.device.type == "meta", (
        f"you were handed device=meta but the tensor came back on '{out.device}' - "
        "forward the device argument into the creation call."
    )


# -------------------------------------------------------------- make_ones_like


def test_make_ones_like_shape_and_values(ex1):
    f = ex1.fn("make_ones_like")
    base = torch.randn(2, 3)
    out = _returned(f(base), "make_ones_like")
    assert tuple(out.shape) == (2, 3), (
        f"'like' means the same shape as x: expected (2, 3), got {tuple(out.shape)}."
    )
    assert torch.equal(out, torch.ones(2, 3)), (
        f"every entry must be 1, got {out.tolist()}."
    )


def test_make_ones_like_preserves_dtype(ex1):
    f = ex1.fn("make_ones_like")
    for dt in (torch.float64, torch.int32, torch.bool):
        base = torch.zeros(2, 2, dtype=dt)
        out = f(base)
        assert out.dtype == dt, (
            f"x had dtype {dt} so the result must too, got {out.dtype}. "
            "Building from x.shape alone silently drops the dtype (and the device) - "
            "there is a whole family of *_like creation functions for this reason."
        )


def test_make_ones_like_preserves_device(ex1):
    f = ex1.fn("make_ones_like")
    base = torch.zeros(2, 3, device=META)
    out = f(base)
    assert out.device.type == "meta", (
        f"x lived on device 'meta', so the ones must too, got '{out.device}'. "
        "'same device as x' is part of the docstring."
    )


def test_make_ones_like_leaves_input_untouched(ex1):
    f = ex1.fn("make_ones_like")
    base = torch.randn(3, 2)
    snapshot = base.clone()
    out = f(base)
    assert torch.equal(base, snapshot), (
        "make_ones_like must CREATE a new tensor, not fill x with ones in place - "
        "your input tensor was modified."
    )
    out[0, 0] = 123.0
    assert torch.equal(base, snapshot), (
        "the returned tensor still shares memory with x: writing to the result changed x. "
        "It must be independent storage."
    )


# ---------------------------------------------------------------- make_arange


def test_make_arange_is_end_exclusive(ex1):
    f = ex1.fn("make_arange")
    out = _returned(f(0, 5), "make_arange")
    assert tuple(out.shape) == (5,), (
        f"arange(0, 5) covers 0,1,2,3,4 -> 5 elements, got shape {tuple(out.shape)}. "
        "The end is EXCLUSIVE (see the markdown cell above the exercise)."
    )
    assert torch.equal(out.cpu().to(torch.int64), torch.arange(5)), (
        f"expected [0, 1, 2, 3, 4], got {out.tolist()} - the end value must NOT appear."
    )


def test_make_arange_with_step(ex1):
    f = ex1.fn("make_arange")
    out = f(0, 5, 2)
    assert torch.equal(out.cpu().to(torch.int64), torch.tensor([0, 2, 4])), (
        f"start=0, end=5, step=2 -> [0, 2, 4], got {out.tolist()}. "
        "The step argument is the third positional parameter of your signature."
    )
    out2 = f(1, 7, 3)
    assert torch.equal(out2.cpu().to(torch.int64), torch.tensor([1, 4])), (
        f"start=1, end=7, step=3 -> [1, 4], got {out2.tolist()} "
        "(7 is excluded, and counting starts at start, not at 0)."
    )


def test_make_arange_empty_range(ex1):
    f = ex1.fn("make_arange")
    out = f(3, 3)
    assert out.numel() == 0, (
        f"start == end means nothing is in [start, end), so the result is EMPTY; "
        f"you returned {out.tolist()}."
    )
    assert out.dim() == 1, (
        f"the result is documented as 1D even when empty, got {out.dim()} dims."
    )


def test_make_arange_default_dtype_is_int64(ex1):
    f = ex1.fn("make_arange")
    out = f(0, 5, 1)
    assert out.dtype == torch.int64, (
        f"integer start/end/step with no dtype requested gives an integer tensor "
        f"(torch.int64), got {out.dtype}. Index-like ranges should stay integers."
    )


def test_make_arange_forwards_dtype_and_device(ex1):
    f = ex1.fn("make_arange")
    out = f(0, 5, 2, dtype=torch.float32)
    assert out.dtype == torch.float32, (
        f"you were handed dtype=torch.float32 but got {out.dtype} - pass it through."
    )
    assert torch.allclose(out, torch.tensor([0.0, 2.0, 4.0])), (
        f"changing the dtype must not change which values are produced, got {out.tolist()}."
    )
    dev = f(0, 5, 2, device=META)
    assert dev.device.type == "meta", (
        f"you were handed device=meta but got '{dev.device}' - forward the device."
    )


# -------------------------------------------------------------- make_linspace


def test_make_linspace_is_end_inclusive(ex1):
    f = ex1.fn("make_linspace")
    out = _returned(f(0.0, 1.0, 5), "make_linspace")
    assert out.numel() == 5, (
        f"steps=5 means exactly 5 values, got {out.numel()}. "
        "linspace is told HOW MANY points, not how big a step."
    )
    assert abs(float(out[-1]) - 1.0) < 1e-5, (
        f"the last value must be end=1.0 (linspace is end-INCLUSIVE, unlike arange), "
        f"got {float(out[-1])}. Building this from a range with step (end-start)/steps "
        "stops one step short."
    )
    assert abs(float(out[0]) - 0.0) < 1e-5, (
        f"the first value must be start=0.0, got {float(out[0])}."
    )


def test_make_linspace_values_evenly_spaced(ex1):
    f = ex1.fn("make_linspace")
    out = f(-2.0, 3.0, 6)
    assert torch.allclose(out.cpu().float(), torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0, 3.0]), atol=1e-5), (
        f"from -2 to 3 in 6 points the spacing is (end-start)/(steps-1) = 1.0, "
        f"so [-2, -1, 0, 1, 2, 3]; you produced {out.tolist()}. "
        "Dividing by steps instead of steps-1 is the classic off-by-one here."
    )


def test_make_linspace_single_step(ex1):
    f = ex1.fn("make_linspace")
    out = f(2.5, 9.0, 1)
    assert out.numel() == 1, (
        f"steps=1 must give exactly one value, got {out.numel()}."
    )
    assert abs(float(out[0]) - 2.5) < 1e-5, (
        f"with a single step torch returns the START value, got {float(out[0])}. "
        "Watch out for a division by (steps-1) = 0 in a hand-rolled version."
    )


def test_make_linspace_forwards_dtype_and_device(ex1):
    f = ex1.fn("make_linspace")
    out = f(0.0, 1.0, 5, dtype=torch.float64)
    assert out.dtype == torch.float64, (
        f"you were handed dtype=torch.float64 but got {out.dtype} - pass it through."
    )
    dev = f(0.0, 1.0, 5, device=META)
    assert dev.device.type == "meta", (
        f"you were handed device=meta but got '{dev.device}' - forward the device."
    )


def test_make_linspace_default_dtype_is_float(ex1):
    f = ex1.fn("make_linspace")
    out = f(0.0, 1.0, 5)
    assert out.dtype.is_floating_point, (
        f"evenly spaced values between two floats are floating point, got {out.dtype}."
    )


# ----------------------------------------------------------------- make_randn


def test_make_randn_shape_and_dtype(ex1):
    f = ex1.fn("make_randn")
    out = _returned(f((2, 3), seed=0), "make_randn")
    assert tuple(out.shape) == (2, 3), (
        f"asked for shape (2, 3), got {tuple(out.shape)}."
    )
    assert out.dtype == torch.float32, (
        f"with no dtype requested, random normal values are float32, got {out.dtype}."
    )
    out_list = f([4, 5], seed=0)
    assert tuple(out_list.shape) == (4, 5), (
        f"the signature says Sequence[int], so a list shape must work: got {tuple(out_list.shape)}."
    )


def test_make_randn_same_seed_is_reproducible(ex1):
    f = ex1.fn("make_randn")
    a = f((3, 4), seed=1234)
    b = f((3, 4), seed=1234)
    assert torch.equal(a, b), (
        "two calls with the SAME seed must produce bit-identical tensors, yours differ. "
        "You are drawing from the global RNG without setting its state from `seed` "
        "(that is the whole point of the seed argument - see the reproducibility note "
        "in the first markdown cell)."
    )


def test_make_randn_different_seed_gives_different_values(ex1):
    f = ex1.fn("make_randn")
    a = f((3, 4), seed=0)
    b = f((3, 4), seed=999)
    assert not torch.equal(a, b), (
        "two different seeds produced identical tensors - the seed is being ignored or "
        "hard-coded, so your 'random' data is the same every time."
    )


def test_make_randn_seed_none_still_works(ex1):
    f = ex1.fn("make_randn")
    out = f((2, 3), seed=None)
    assert tuple(out.shape) == (2, 3), (
        f"seed=None is the default and must still return a (2, 3) tensor, "
        f"got {tuple(out.shape)}. Guard the seeding, do not make the seed mandatory."
    )
    assert torch.isfinite(out).all(), "seed=None produced non-finite values."


def test_make_randn_is_standard_normal_not_uniform(ex1):
    f = ex1.fn("make_randn")
    out = f((4096,), seed=7).double()
    lo, hi = float(out.min()), float(out.max())
    assert lo < -1.0 and hi > 1.0, (
        f"4096 samples spanned only [{lo:.3f}, {hi:.3f}]. A standard NORMAL distribution "
        "is centred at 0 and unbounded; a uniform [0, 1) sampler is the usual mix-up - "
        "check which torch random function you called."
    )
    assert abs(float(out.mean())) < 0.2, (
        f"sample mean was {float(out.mean()):.3f}; a standard normal has mean 0."
    )
    assert 0.75 < float(out.std()) < 1.3, (
        f"sample std was {float(out.std()):.3f}; a standard normal has std 1."
    )


def test_make_randn_forwards_dtype_and_device(ex1):
    f = ex1.fn("make_randn")
    out = f((2, 3), seed=0, dtype=torch.float64)
    assert out.dtype == torch.float64, (
        f"you were handed dtype=torch.float64 but got {out.dtype} - pass it through "
        "(a later .to(dtype) also works, but do not silently return float32)."
    )
    dev = f((2, 3), seed=0, device=META)
    assert dev.device.type == "meta", (
        f"you were handed device=meta but got '{dev.device}' - forward the device."
    )


# -------------------------------------------------------- cast_dtype_and_move


def test_cast_dtype_and_move_changes_dtype(ex1):
    f = ex1.fn("cast_dtype_and_move")
    x = torch.tensor([1, 2, 3])
    out = _returned(f(x, torch.device("cpu"), torch.float32), "cast_dtype_and_move")
    assert out.dtype == torch.float32, (
        f"asked for dtype torch.float32, got {out.dtype}. Note the argument ORDER in "
        "this signature: (x, device, dtype)."
    )
    assert torch.allclose(out, torch.tensor([1.0, 2.0, 3.0])), (
        f"casting int64 -> float32 must preserve the values, got {out.tolist()}."
    )


def test_cast_dtype_and_move_moves_device(ex1):
    f = ex1.fn("cast_dtype_and_move")
    x = torch.tensor([1, 2, 3])
    out = f(x, META, torch.float32)
    assert out.device.type == "meta", (
        f"asked to move to device 'meta', tensor came back on '{out.device}'. "
        "Both jobs - cast AND move - have to happen."
    )
    assert out.dtype == torch.float32, (
        f"the move must not lose the requested dtype: got {out.dtype}."
    )


def test_cast_dtype_and_move_preserves_shape_and_values(ex1):
    f = ex1.fn("cast_dtype_and_move")
    x = torch.randn(2, 3, 4, dtype=torch.float64)
    out = f(x, torch.device("cpu"), torch.float32)
    assert tuple(out.shape) == (2, 3, 4), (
        f"changing dtype/device must not change the shape: {tuple(x.shape)} -> {tuple(out.shape)}."
    )
    assert torch.allclose(out.double(), x, atol=1e-6), (
        "float64 -> float32 changed the values by more than rounding; you are not "
        "converting the same tensor."
    )


def test_cast_dtype_and_move_leaves_input_alone(ex1):
    f = ex1.fn("cast_dtype_and_move")
    x = torch.tensor([1, 2, 3])
    snapshot = x.clone()
    _ = f(x, torch.device("cpu"), torch.float32)
    assert x.dtype == torch.int64, (
        f"the input tensor's dtype changed to {x.dtype}. Casting is OUT-OF-PLACE: it "
        "returns a new tensor and leaves the caller's tensor as it was."
    )
    assert torch.equal(x, snapshot), "the input tensor's values were modified."


# ------------------------------------------------------------- reshape_tensor


def test_reshape_tensor_shape_and_row_major_order(ex1):
    f = ex1.fn("reshape_tensor")
    x = torch.arange(6)
    out = _returned(f(x, (2, 3)), "reshape_tensor")
    assert tuple(out.shape) == (2, 3), (
        f"asked for (2, 3), got {tuple(out.shape)}."
    )
    assert torch.equal(out.cpu().to(torch.int64), torch.tensor([[0, 1, 2], [3, 4, 5]])), (
        f"reshape fills ROW-MAJOR (last index varies fastest): [[0,1,2],[3,4,5]]; "
        f"you produced {out.tolist()}. If you got the column-major layout you have "
        "reshaped and transposed, which is not the same operation."
    )


def test_reshape_tensor_handles_noncontiguous_input(ex1):
    f = ex1.fn("reshape_tensor")
    x = _noncontiguous_2d()
    try:
        out = f(x, (12,))
    except RuntimeError as e:
        pytest.fail(
            "reshape_tensor raised on a NON-CONTIGUOUS input "
            f"(x = torch.arange(24.).reshape(4, 6)[:, :3], strides (6, 1)): {e}\n"
            "That is exactly the difference this section is teaching: the strict, "
            "zero-copy operation refuses non-contiguous memory, while reshape is "
            "allowed to fall back to a copy. reshape_tensor must succeed here."
        )
    assert tuple(out.shape) == (12,), f"expected shape (12,), got {tuple(out.shape)}."
    assert torch.equal(out.cpu(), x.reshape(-1)), (
        f"values/order are wrong after reshaping a strided tensor: got {out.tolist()}."
    )


def test_reshape_tensor_accepts_minus_one(ex1):
    f = ex1.fn("reshape_tensor")
    x = torch.arange(24).reshape(2, 3, 4)
    out = f(x, (2, -1))
    assert tuple(out.shape) == (2, 12), (
        f"-1 means 'infer this dimension from the number of elements' -> (2, 12), "
        f"got {tuple(out.shape)}."
    )


def test_reshape_tensor_leaves_input_shape_alone(ex1):
    f = ex1.fn("reshape_tensor")
    x = torch.arange(6)
    out = f(x, (2, 3))
    assert tuple(x.shape) == (6,), (
        f"the input's own shape changed to {tuple(x.shape)}. Reshaping returns a new "
        "tensor object (sharing memory or not); it does not re-shape the caller's tensor. "
        "Beware the trailing-underscore in-place variants."
    )
    assert out is not None, "reshape_tensor returned None - did you forget to `return`?"


# ---------------------------------------------------------------- view_tensor


def test_view_tensor_shape_and_values(ex1):
    f = ex1.fn("view_tensor")
    x = torch.arange(6)
    out = _returned(f(x, (2, 3)), "view_tensor")
    assert tuple(out.shape) == (2, 3), f"asked for (2, 3), got {tuple(out.shape)}."
    assert torch.equal(out.cpu().to(torch.int64), torch.tensor([[0, 1, 2], [3, 4, 5]])), (
        f"row-major order expected, got {out.tolist()}."
    )


def test_view_tensor_is_zero_copy(ex1):
    f = ex1.fn("view_tensor")
    x = torch.arange(6, dtype=torch.float32)
    out = f(x, (2, 3))
    assert out.data_ptr() == x.data_ptr(), (
        "the returned tensor does not start at the same memory address as x, so you "
        "allocated a copy. The docstring says this one must NOT allocate new memory - "
        "it only reinterprets the existing buffer with new strides."
    )
    out[0, 0] = 99.0
    assert float(x[0]) == 99.0, (
        "writing into the result did not change x, so the two do not share storage. "
        "A view aliases its base: that is both its superpower and its footgun."
    )


def test_view_tensor_rejects_noncontiguous_slice(ex1):
    f = ex1.fn("view_tensor")
    x = _noncontiguous_2d()
    try:
        out = f(x, (12,))
    except (RuntimeError, ValueError):
        return  # correct: refusing non-contiguous memory is the documented behaviour
    pytest.fail(
        "view_tensor silently succeeded on a NON-CONTIGUOUS input "
        f"(x = torch.arange(24.).reshape(4, 6)[:, :3], strides {x.stride()}) and returned shape "
        f"{tuple(out.shape)}.\nThe error is the lesson here: this operation is "
        "zero-copy, and there is no way to re-stride that gappy buffer into (12,) "
        "without copying, so torch must refuse. If you silently fell back to the "
        "copying variant, or called .contiguous() first, you have hidden a real "
        "memory allocation from the caller."
    )


def test_view_tensor_rejects_transposed_input(ex1):
    f = ex1.fn("view_tensor")
    x = torch.arange(12, dtype=torch.float32).reshape(3, 4).t()  # (4, 3), non-contiguous
    try:
        f(x, (12,))
    except (RuntimeError, ValueError):
        return
    pytest.fail(
        "view_tensor succeeded on a transposed (non-contiguous) tensor. transpose only "
        "swaps strides - the elements are still stored in the old order - so flattening "
        "it into (12,) needs a copy and must raise here."
    )


# ------------------------------------------------------------ flatten_from_dim


def test_flatten_from_dim_default_flattens_everything(ex1):
    f = ex1.fn("flatten_from_dim")
    x = torch.arange(24).reshape(2, 3, 4)
    out = _returned(f(x), "flatten_from_dim")
    assert tuple(out.shape) == (24,), (
        f"the default start_dim=0 flattens the whole tensor into 1D -> (24,), "
        f"got {tuple(out.shape)}."
    )
    assert torch.equal(out.cpu().to(torch.int64), torch.arange(24)), (
        f"flattening is row-major, so the order is 0..23; got {out.tolist()}."
    )


def test_flatten_from_dim_keeps_leading_dims(ex1):
    f = ex1.fn("flatten_from_dim")
    x = torch.randn(2, 3, 4)
    out = f(x, start_dim=1)
    assert tuple(out.shape) == (2, 12), (
        f"start_dim=1 keeps dim 0 and merges the REST: (2, 3, 4) -> (2, 12), "
        f"got {tuple(out.shape)}. This is the 'flatten the features, keep the batch' "
        "move you will use before every classifier head."
    )
    assert torch.equal(out, x.reshape(2, 12)), (
        "the flattened values are not in row-major order within each batch item."
    )


def test_flatten_from_dim_element_order(ex1):
    f = ex1.fn("flatten_from_dim")
    x = torch.arange(24).reshape(2, 3, 4)
    out = f(x, start_dim=1)
    assert int(out[0, 5]) == int(x[0, 1, 1]), (
        f"element (0, 1, 1) of the input should land at flat position 1*4 + 1 = 5, "
        f"but out[0, 5] = {int(out[0, 5])} instead of {int(x[0, 1, 1])}. "
        "The LAST axis must vary fastest."
    )


def test_flatten_from_dim_noop_when_nothing_to_merge(ex1):
    f = ex1.fn("flatten_from_dim")
    x = torch.randn(2, 3, 4)
    out = f(x, start_dim=2)
    assert tuple(out.shape) == (2, 3, 4), (
        f"start_dim=2 merges only the last axis with itself, so the shape is unchanged: "
        f"expected (2, 3, 4), got {tuple(out.shape)}."
    )


def test_flatten_from_dim_negative_start_dim(ex1):
    f = ex1.fn("flatten_from_dim")
    x = torch.randn(2, 3, 4)
    out = f(x, start_dim=-2)
    assert tuple(out.shape) == (2, 12), (
        f"start_dim=-2 counts from the back, so the last two axes merge: (2, 12), "
        f"got {tuple(out.shape)}. Negative dims are normal in torch code - slicing "
        "x.shape[:start_dim] by hand is where they usually break."
    )


def test_flatten_from_dim_handles_noncontiguous_input(ex1):
    f = ex1.fn("flatten_from_dim")
    x = _noncontiguous_2d()
    try:
        out = f(x, start_dim=0)
    except RuntimeError as e:
        pytest.fail(
            f"flatten_from_dim raised on a non-contiguous input: {e}\n"
            "torch.flatten works on strided tensors (it copies when it must). If you "
            "built this out of the strict zero-copy reshape operation it will explode "
            "on anything that came out of a slice, a transpose or a permute."
        )
    assert tuple(out.shape) == (12,), f"expected (12,), got {tuple(out.shape)}."
    assert torch.equal(out.cpu(), x.reshape(-1)), (
        f"wrong values after flattening a strided tensor: got {out.tolist()}."
    )


# --------------------------------------------------------- add_singleton_dim


def test_add_singleton_dim_positions(ex1):
    f = ex1.fn("add_singleton_dim")
    x = torch.randn(5, 7)
    _returned(f(x, 0), "add_singleton_dim")
    assert tuple(f(x, 0).shape) == (1, 5, 7), (
        f"dim=0 inserts the new axis in FRONT -> (1, 5, 7), got {tuple(f(x, 0).shape)}."
    )
    assert tuple(f(x, 1).shape) == (5, 1, 7), (
        f"dim=1 inserts BETWEEN the two axes -> (5, 1, 7), got {tuple(f(x, 1).shape)}."
    )
    assert tuple(f(x, 2).shape) == (5, 7, 1), (
        f"dim=2 == x.ndim appends at the END -> (5, 7, 1), got {tuple(f(x, 2).shape)}."
    )


def test_add_singleton_dim_negative_dim(ex1):
    f = ex1.fn("add_singleton_dim")
    x = torch.randn(5, 7)
    assert tuple(f(x, -1).shape) == (5, 7, 1), (
        f"dim=-1 means 'last axis of the RESULT' -> (5, 7, 1), got {tuple(f(x, -1).shape)}. "
        "This is the shape you need to broadcast a per-row vector across columns."
    )
    assert tuple(f(x, -2).shape) == (5, 1, 7), (
        f"dim=-2 -> (5, 1, 7), got {tuple(f(x, -2).shape)}."
    )


def test_add_singleton_dim_preserves_values_and_input(ex1):
    f = ex1.fn("add_singleton_dim")
    x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    snapshot = x.clone()
    out = f(x, 1)
    assert out.numel() == x.numel(), (
        f"inserting a size-1 axis adds no data: {x.numel()} elements in, "
        f"{out.numel()} out. (Did you repeat/expand instead?)"
    )
    assert torch.equal(out.reshape(2, 3), snapshot), (
        f"the values changed: {out.tolist()}."
    )
    assert tuple(x.shape) == (2, 3), (
        f"the input's shape changed to {tuple(x.shape)} - this operation is "
        "out-of-place, it returns a new view."
    )


# ------------------------------------------------------ remove_singleton_dims


def test_remove_singleton_dims_default_removes_all(ex1):
    f = ex1.fn("remove_singleton_dims")
    _returned(f(torch.randn(2, 1, 3)), "remove_singleton_dims")
    assert tuple(f(torch.randn(2, 1, 3)).shape) == (2, 3), (
        f"dim=None means remove EVERY size-1 axis: (2, 1, 3) -> (2, 3), "
        f"got {tuple(f(torch.randn(2, 1, 3)).shape)}."
    )
    out = f(torch.randn(1, 1, 4, 1))
    assert tuple(out.shape) == (4,), (
        f"(1, 1, 4, 1) with dim=None -> (4,), got {tuple(out.shape)}."
    )


def test_remove_singleton_dims_explicit_dim_removes_only_that_one(ex1):
    f = ex1.fn("remove_singleton_dims")
    x = torch.randn(1, 2, 1, 3)
    out = f(x, dim=2)
    assert tuple(out.shape) == (1, 2, 3), (
        f"dim=2 must remove ONLY axis 2: (1, 2, 1, 3) -> (1, 2, 3), got {tuple(out.shape)}. "
        "You are ignoring the dim argument and squeezing everything, which silently "
        "eats a batch dimension of size 1 - a classic source of shape bugs later."
    )


def test_remove_singleton_dims_non_singleton_dim_is_a_noop(ex1):
    f = ex1.fn("remove_singleton_dims")
    x = torch.randn(2, 1, 3)
    out = f(x, dim=0)
    assert tuple(out.shape) == (2, 1, 3), (
        f"axis 0 has size 2, not 1, so asking to squeeze it must change NOTHING "
        f"(torch's documented behaviour); expected (2, 1, 3), got {tuple(out.shape)}. "
        "Do not raise, and do not fall back to squeezing everything."
    )


def test_remove_singleton_dims_negative_dim(ex1):
    f = ex1.fn("remove_singleton_dims")
    x = torch.randn(2, 1, 3)
    out = f(x, dim=-2)
    assert tuple(out.shape) == (2, 3), (
        f"dim=-2 addresses the size-1 axis from the back: (2, 1, 3) -> (2, 3), "
        f"got {tuple(out.shape)}."
    )


def test_remove_singleton_dims_all_ones_becomes_scalar(ex1):
    f = ex1.fn("remove_singleton_dims")
    out = f(torch.randn(1, 1, 1))
    assert out.dim() == 0, (
        f"if every axis has size 1 there is nothing left to keep: the result is a "
        f"0-dim (scalar) tensor, got {out.dim()} dims / shape {tuple(out.shape)}."
    )


def test_remove_singleton_dims_preserves_values_and_input(ex1):
    f = ex1.fn("remove_singleton_dims")
    x = torch.arange(6, dtype=torch.float32).reshape(2, 1, 3)
    snapshot = x.clone()
    out = f(x)
    assert torch.equal(out.reshape(2, 1, 3), snapshot), (
        f"removing a size-1 axis must not touch the data, got {out.tolist()}."
    )
    assert tuple(x.shape) == (2, 1, 3), (
        f"the input's shape changed to {tuple(x.shape)} - this returns a new view "
        "instead of modifying the caller's tensor."
    )


# ------------------------------------------------------------ transpose_last_two


def test_transpose_last_two_2d(ex1):
    f = ex1.fn("transpose_last_two")
    x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    out = _returned(f(x), "transpose_last_two")
    assert tuple(out.shape) == (3, 2), (
        f"(2, 3) -> (3, 2), got {tuple(out.shape)}."
    )
    assert torch.equal(out, x.transpose(0, 1)), (
        f"out[j, i] must equal x[i, j]; you produced {out.tolist()} from {x.tolist()}. "
        "A reshape to the swapped shape is NOT a transpose - it keeps the memory order."
    )


def test_transpose_last_two_3d(ex1):
    f = ex1.fn("transpose_last_two")
    x = torch.randn(2, 3, 4)
    out = f(x)
    assert tuple(out.shape) == (2, 4, 3), (
        f"only the last two axes swap, the batch axis stays in front: (2, 3, 4) -> "
        f"(2, 4, 3), got {tuple(out.shape)}."
    )
    assert torch.equal(out, x.transpose(1, 2)), (
        "shape is right but the elements are not the transpose of x: out[b, j, i] must "
        "equal x[b, i, j]."
    )


def test_transpose_last_two_4d_keeps_all_leading_dims(ex1):
    f = ex1.fn("transpose_last_two")
    x = torch.randn(2, 3, 4, 5)
    out = f(x)
    assert tuple(out.shape) == (2, 3, 5, 4), (
        f"(B, H, T, Dh) -> (B, H, Dh, T): expected (2, 3, 5, 4), got {tuple(out.shape)}. "
        "Hard-coding axis numbers (or using .T / reversing all dims) breaks as soon as "
        "there is more than one leading dim - and attention scores are computed on 4D "
        "tensors. Address the last two axes RELATIVE to the end."
    )
    assert torch.equal(out, x.transpose(-1, -2)), (
        "shape is right but the values are not the last-two-axis transpose."
    )


def test_transpose_last_two_leaves_input_alone(ex1):
    f = ex1.fn("transpose_last_two")
    x = torch.randn(2, 3, 4)
    snapshot = x.clone()
    _ = f(x)
    assert tuple(x.shape) == (2, 3, 4) and torch.equal(x, snapshot), (
        "the input was modified; transposing returns a new (re-strided) tensor and "
        "leaves the caller's tensor as it was."
    )


# -------------------------------------------------------- permute_bhwc_to_bchw


def test_permute_bhwc_to_bchw_shape(ex1):
    f = ex1.fn("permute_bhwc_to_bchw")
    x = torch.randn(2, 4, 5, 3)  # B=2, H=4, W=5, C=3  (H != W on purpose)
    out = _returned(f(x), "permute_bhwc_to_bchw")
    assert tuple(out.shape) == (2, 3, 4, 5), (
        f"(B=2, H=4, W=5, C=3) must become (B=2, C=3, H=4, W=5), got {tuple(out.shape)}. "
        "H and W are deliberately different here: if you get (2, 3, 5, 4) you also "
        "swapped height and width, which a square test image would have hidden."
    )


def test_permute_bhwc_to_bchw_elementwise(ex1):
    f = ex1.fn("permute_bhwc_to_bchw")
    x = torch.randn(2, 4, 5, 3)
    out = f(x)
    assert torch.equal(out, x.permute(0, 3, 1, 2)), (
        "the shape may be right but the elements are not: out[b, c, h, w] must be "
        "exactly x[b, h, w, c]. Reshaping into (B, C, H, W) reinterprets the bytes in "
        "the wrong order and scrambles the image; the axes have to be genuinely reordered."
    )


def test_permute_bhwc_to_bchw_leaves_input_alone(ex1):
    f = ex1.fn("permute_bhwc_to_bchw")
    x = torch.randn(2, 4, 5, 3)
    snapshot = x.clone()
    _ = f(x)
    assert tuple(x.shape) == (2, 4, 5, 3) and torch.equal(x, snapshot), (
        "the input was modified - reordering axes is an out-of-place operation."
    )


# -------------------------------------------------------------- make_contiguous


def test_make_contiguous_fixes_a_strided_slice(ex1):
    f = ex1.fn("make_contiguous")
    x = _noncontiguous_2d()
    out = _returned(f(x), "make_contiguous")
    assert out.is_contiguous(), (
        f"the input had strides {x.stride()} (gaps in memory) and the result still "
        "reports is_contiguous() == False. That is the whole job of this function."
    )
    assert tuple(out.shape) == tuple(x.shape), (
        f"making a tensor contiguous must not change its shape: {tuple(x.shape)} -> "
        f"{tuple(out.shape)}."
    )
    assert torch.equal(out.cpu(), x), (
        f"the values changed while re-packing the memory: expected {x.tolist()}, "
        f"got {out.tolist()}."
    )


def test_make_contiguous_fixes_a_transposed_tensor(ex1):
    f = ex1.fn("make_contiguous")
    x = torch.arange(12, dtype=torch.float32).reshape(3, 4).t()  # (4, 3), non-contiguous
    out = f(x)
    assert out.is_contiguous(), (
        "a transposed tensor only has permuted strides; after this call the elements "
        "must actually be laid out row-major, but is_contiguous() is still False."
    )
    assert torch.equal(out, x), (
        f"re-packing must preserve the logical values: expected {x.tolist()}, got {out.tolist()}."
    )


def test_make_contiguous_copies_instead_of_aliasing(ex1):
    f = ex1.fn("make_contiguous")
    x = _noncontiguous_2d()
    snapshot = x.clone()
    out = f(x)
    assert torch.equal(x, snapshot), (
        "the input tensor was modified. Making a copy in the new layout must leave "
        "the caller's tensor untouched."
    )
    assert out.data_ptr() != x.data_ptr(), (
        "the result starts at the same address as the non-contiguous input, so no "
        "re-packing happened - a genuinely non-contiguous tensor cannot become "
        "contiguous without new memory."
    )


def test_make_contiguous_is_a_noop_when_already_contiguous(ex1):
    f = ex1.fn("make_contiguous")
    x = torch.randn(3, 4)
    assert x.is_contiguous()
    out = f(x)
    assert out.is_contiguous() and torch.equal(out, x), (
        "an already-contiguous tensor must come back unchanged."
    )
    assert out.data_ptr() == x.data_ptr(), (
        "x was already contiguous, so there was nothing to do - but you returned a "
        "fresh allocation. The docstring says 'check if contiguous and if NOT make it "
        "contiguous'; torch's own call already does that check for you, so an "
        "unconditional clone is a wasted copy of the whole tensor."
    )


def test_make_contiguous_preserves_dtype_and_device(ex1):
    f = ex1.fn("make_contiguous")
    x = torch.arange(24, dtype=torch.float64).reshape(4, 6)[:, :3]
    out = f(x)
    assert out.dtype == torch.float64, (
        f"changing the memory layout must not change the dtype, got {out.dtype} "
        f"(input was {_sig(x)})."
    )
    assert out.device == x.device, (
        f"changing the memory layout must not move the tensor: {x.device} -> {out.device}."
    )
