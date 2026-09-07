"""ex2 -- AdamW from scratch, the training step, and parameter initialization.

Contracts these checks enforce (all of them come from the notebook itself, cells 14-24):

* ``init_adamw_state``  m, v are zeros *like p* (shape, dtype, device), detached, t == 0.
* ``adamw_step_``       decoupled weight decay + bias correction, in place, grad untouched.
                        The strongest check here runs your update side by side with
                        ``torch.optim.AdamW`` on the same parameter and the same gradients:
                        if your moments, your bias correction and your decay are all right,
                        the two trajectories are identical.
* ``adamw_step_many_``  the same, applied to a whole list of parameters.
* ``train_step_mse``    train mode -> zero_grad -> forward -> loss -> backward -> step,
                        returning a Python float.
* ``fan_in_fan_out``    for a Linear weight of shape (out, in) the answer is (in, out).
* ``xavier_uniform_``   U(-bound, bound) with bound = gain * sqrt(6 / (fan_in + fan_out)).
* ``kaiming_uniform_``  U(-bound, bound) with bound = sqrt(3) * sqrt(2) / sqrt(fan_in).
* ``init_linear_``      dispatch over the three schemes, bias zeroed, done in place.

Every hyper-parameter used below is deliberately *not* a PyTorch default, so an
implementation that ignores its arguments and hardcodes lr=1e-3 / betas=(0.9, 0.999)
cannot pass by accident.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn

# Non-default AdamW hyper-parameters (see module docstring).
LR = 0.05
BETAS = (0.85, 0.99)
EPS = 1e-7
WD = 0.1


# ---------------------------------------------------------------- helpers --


def _fresh_state(ex2, p):
    """A zeroed AdamWState for ``p``.

    Built straight from the notebook's own dataclass so that the ``adamw_step_``
    checks stay independent of whether ``init_adamw_state`` is written yet.
    """
    AdamWState = ex2.cls("AdamWState")
    return AdamWState(m=torch.zeros_like(p), v=torch.zeros_like(p), t=0)


def _t_of(state, who):
    """state.t as an int (an int, a float or a 0-dim tensor are all accepted)."""
    t = getattr(state, "t", None)
    assert t is not None, f"{who}: the returned state has no step counter `t`."
    if torch.is_tensor(t):
        t = t.item()
    return int(t)


def _returned_state(state, who):
    assert state is not None, (
        f"{who} returned None. The step counter and the moments have to survive from one "
        f"call to the next, so the function must hand the updated AdamWState back to the "
        f"caller -- that is what the `-> AdamWState` in the signature means."
    )
    return state


def _torch_adamw(params, grad_seq, lr=LR, betas=BETAS, eps=EPS, weight_decay=WD):
    """Reference trajectory: torch.optim.AdamW fed exactly the same gradients."""
    refs = [torch.nn.Parameter(p.clone().detach()) for p in params]
    opt = torch.optim.AdamW(refs, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
    for grads in grad_seq:
        opt.zero_grad(set_to_none=True)
        for r, g in zip(refs, grads):
            r.grad = g.clone()
        opt.step()
    return [r.detach() for r in refs], opt


def _grad_seq(shapes, n_steps, seed=1234):
    """A fixed gradient sequence, so student and reference see identical inputs."""
    g = torch.Generator().manual_seed(seed)
    return [[torch.randn(s, generator=g) for s in shapes] for _ in range(n_steps)]


def _uniform_bound_report(w, bound, name, formula):
    """Shared distribution check for the two uniform initializers."""
    assert torch.count_nonzero(w) > 0, (
        f"{name}: the tensor came back untouched (still all zeros). These are `_` "
        f"functions: they fill the tensor they are handed, in place, instead of "
        f"returning a freshly allocated one."
    )
    lo, hi = float(w.min()), float(w.max())
    std, mean = float(w.std()), float(w.mean())
    n = w.numel()
    assert max(abs(lo), abs(hi)) <= bound * (1 + 1e-5), (
        f"{name}: sampled a value of magnitude {max(abs(lo), abs(hi)):.5f}, but the "
        f"documented bound is {bound:.5f} ({formula}). Nothing may fall outside "
        f"[-bound, bound] -- if you sampled from a normal distribution instead of a "
        f"uniform one, the tails leak out like this."
    )
    assert max(abs(lo), abs(hi)) >= 0.97 * bound, (
        f"{name}: over {n} samples the largest magnitude drawn is only "
        f"{max(abs(lo), abs(hi)):.5f}, so your bound is smaller than the documented "
        f"{bound:.5f} ({formula}). Re-check which fans go into the formula and whether "
        f"the gain / the sqrt(6) is there."
    )
    assert abs(mean) <= 0.02 * bound, (
        f"{name}: sample mean is {mean:.5f}, not ~0. The distribution is symmetric: "
        f"U(-bound, +bound), not U(0, bound)."
    )
    assert abs(std - bound / math.sqrt(3)) <= 0.05 * bound, (
        f"{name}: sample std is {std:.5f} but a uniform distribution on "
        f"[-{bound:.5f}, {bound:.5f}] has std bound/sqrt(3) = {bound / math.sqrt(3):.5f}. "
        f"You are sampling from the wrong distribution (a normal with std=bound gives "
        f"exactly this symptom)."
    )


def _require_cuda():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device on this machine")
    try:
        (torch.zeros(1, device="cuda") + 1).cpu()
    except Exception as e:  # a present-but-unusable GPU is not the student's problem
        pytest.skip(f"CUDA present but unusable here: {type(e).__name__}")


# ------------------------------------------------------- init_adamw_state --


def test_init_adamw_state_zeros_and_step_counter(ex2):
    fn = ex2.fn("init_adamw_state")
    p = torch.randn(3, 4)

    st = fn(p)

    assert st is not None, "init_adamw_state must return an AdamWState, not None."
    assert st.m.shape == p.shape and st.v.shape == p.shape, (
        f"m/v must have the SAME shape as the parameter: p is {tuple(p.shape)} but got "
        f"m={tuple(st.m.shape)}, v={tuple(st.v.shape)}. Adam keeps one moment estimate "
        f"per weight, not one per layer."
    )
    assert torch.count_nonzero(st.m) == 0 and torch.count_nonzero(st.v) == 0, (
        "m and v must start at zero -- the moving averages have not seen a gradient yet. "
        "(Seeding them with p, or with ones, silently biases the first updates.)"
    )
    assert _t_of(st, "init_adamw_state") == 0, (
        f"t must start at 0, got {_t_of(st, 'init_adamw_state')}. adamw_step_ is the "
        f"function that raises it to 1, and it must do so *before* computing "
        f"(1 - beta**t) -- with t=0 the bias correction would divide by zero."
    )


def test_init_adamw_state_matches_param_dtype(ex2):
    fn = ex2.fn("init_adamw_state")
    p = torch.randn(2, 5, dtype=torch.float64)

    st = fn(p)

    assert st.m.dtype == p.dtype and st.v.dtype == p.dtype, (
        f"the parameter is {p.dtype} but the state came back as m={st.m.dtype}, "
        f"v={st.v.dtype}. Creating the buffers from the parameter itself (rather than "
        f"from its shape) is what keeps dtype and device in sync -- otherwise every "
        f"step silently up/down-casts."
    )


def test_init_adamw_state_is_detached_from_autograd(ex2):
    fn = ex2.fn("init_adamw_state")
    p = torch.randn(4, requires_grad=True)

    st = fn(p)

    assert not st.m.requires_grad and not st.v.requires_grad, (
        "optimizer state is bookkeeping, not part of the model: m and v must not "
        "require grad, or every step would extend the autograd graph and leak memory."
    )
    assert st.m.grad_fn is None and st.v.grad_fn is None, (
        "m/v carry a grad_fn, so they were computed *from* p inside the graph (e.g. "
        "`p * 0`). Build them as fresh zero buffers under torch.no_grad() instead."
    )


def test_init_adamw_state_buffers_are_independent(ex2):
    fn = ex2.fn("init_adamw_state")
    p1 = torch.randn(3, 3)
    p2 = torch.randn(3, 3)

    s1 = fn(p1)
    s2 = fn(p2)

    assert s1.m.data_ptr() != s1.v.data_ptr(), (
        "m and v are the same tensor (`m = v = zeros_like(p)` aliases them). They are "
        "two different running averages -- updating one would corrupt the other."
    )
    assert s1.m.data_ptr() != p1.data_ptr(), (
        "m shares storage with the parameter, so updating the moment would rewrite the "
        "weights. The state needs its own memory."
    )
    assert s1.m.data_ptr() != s2.m.data_ptr(), (
        "two different parameters got the same m buffer. AdamW keeps *per-parameter* "
        "state; a shared/cached buffer mixes their gradient histories."
    )


def test_init_adamw_state_does_not_touch_the_param(ex2):
    fn = ex2.fn("init_adamw_state")
    p = torch.randn(4, 6)
    before = p.clone()

    fn(p)

    assert torch.equal(p, before), (
        "init_adamw_state modified the parameter. It only allocates state; the weights "
        "must be bit-identical afterwards."
    )


def test_init_adamw_state_matches_param_device(ex2):
    fn = ex2.fn("init_adamw_state")
    _require_cuda()
    p = torch.randn(3, 2, device="cuda")

    st = fn(p)

    assert st.m.device == p.device and st.v.device == p.device, (
        f"the parameter lives on {p.device} but the state was created on {st.m.device}. "
        f"A cross-device add in the update loop is either a hard error or a silent "
        f"per-step transfer -- create the buffers *from p*, not from a bare shape."
    )


# ------------------------------------------------------------ adamw_step_ --


def test_adamw_step_matches_torch_adamw(ex2):
    fn = ex2.fn("adamw_step_")
    torch.manual_seed(0)
    p = torch.randn(6, 4)
    grad_seq = _grad_seq([(6, 4)], n_steps=6)
    (ref,), _ = _torch_adamw([p], grad_seq)

    state = _fresh_state(ex2, p)
    for (g,) in grad_seq:
        state = _returned_state(
            fn(p, g, state, lr=LR, betas=BETAS, eps=EPS, weight_decay=WD), "adamw_step_"
        )

    assert torch.allclose(p, ref, rtol=1e-4, atol=1e-5), (
        f"after 6 steps your parameter differs from torch.optim.AdamW run with the very "
        f"same lr/betas/eps/weight_decay and the very same gradients "
        f"(max |diff| = {float((p - ref).abs().max()):.3e}).\n"
        f"The three things that make this diverge, in order of likelihood:\n"
        f"  1. weight decay coupled into the gradient (`grad + wd*p`) instead of "
        f"decoupled -- the whole point of AdamW is that the decay bypasses the "
        f"m/v normalisation;\n"
        f"  2. missing or misplaced bias correction (m_hat = m / (1 - beta1**t) with the "
        f"*already incremented* t);\n"
        f"  3. the decay applied to the *new* p: in `p -= lr*(m_hat/(sqrt(v_hat)+eps) + "
        f"wd*p)` every p on the right-hand side is the value from the start of the step."
    )


def test_adamw_step_matches_torch_adamw_without_weight_decay(ex2):
    fn = ex2.fn("adamw_step_")
    torch.manual_seed(0)
    p = torch.randn(5, 3)
    grad_seq = _grad_seq([(5, 3)], n_steps=5, seed=7)
    (ref,), _ = _torch_adamw([p], grad_seq, weight_decay=0.0)

    state = _fresh_state(ex2, p)
    for (g,) in grad_seq:
        state = _returned_state(
            fn(p, g, state, lr=LR, betas=BETAS, eps=EPS, weight_decay=0.0), "adamw_step_"
        )

    assert torch.allclose(p, ref, rtol=1e-4, atol=1e-5), (
        f"with weight_decay=0 AdamW is plain Adam, and your trajectory still differs "
        f"from torch.optim.AdamW (max |diff| = {float((p - ref).abs().max()):.3e}). So "
        f"the disagreement is in the Adam core itself: check the two EMAs "
        f"(m uses grad, v uses grad**2), the bias correction with the *current* t, and "
        f"that eps sits outside the sqrt: m_hat / (sqrt(v_hat) + eps)."
    )


def test_adamw_step_uses_decoupled_weight_decay(ex2):
    fn = ex2.fn("adamw_step_")
    p = torch.randn(4, 4)
    before = p.clone()
    zero_grad = torch.zeros_like(p)

    fn(p, zero_grad, _fresh_state(ex2, p), lr=LR, betas=BETAS, eps=EPS, weight_decay=WD)

    expected = before * (1 - LR * WD)
    assert torch.allclose(p, expected, rtol=1e-5, atol=1e-6), (
        f"with an all-zero gradient the adaptive term is 0/(0+eps) = 0, so the only "
        f"thing left is the decay: p should become exactly p*(1 - lr*wd) = "
        f"p*{1 - LR * WD:.4f}. Got a max deviation of "
        f"{float((p - expected).abs().max()):.3e}. If you folded the decay into the "
        f"gradient (`grad = grad + wd*p`), Adam's normalisation turns that tiny decay "
        f"into a full-sized ~lr step -- that is exactly the Adam-with-L2 behaviour "
        f"AdamW was invented to fix."
    )


def test_adamw_step_first_step_is_about_lr(ex2):
    fn = ex2.fn("adamw_step_")
    p = torch.zeros(64)
    g = torch.randn(64)
    g = g + torch.sign(g) * 0.5  # keep |g| well away from 0

    fn(p, g, _fresh_state(ex2, p), lr=LR, betas=BETAS, eps=EPS, weight_decay=0.0)

    mag = p.abs()
    assert torch.all(mag > 0.9 * LR) and torch.all(mag < 1.1 * LR), (
        f"the very first AdamW step should move each weight by about lr={LR} "
        f"(m_hat/sqrt(v_hat) = g/|g| = +-1 on step 1), but the moves range over "
        f"[{float(mag.min()):.4f}, {float(mag.max()):.4f}].\n"
        f"Without bias correction the first step is off by "
        f"(1-beta1)/sqrt(1-beta2) instead -- that factor is what m_hat = m/(1-beta1**t) "
        f"and v_hat = v/(1-beta2**t) exist to cancel."
    )
    assert torch.equal(torch.sign(p), -torch.sign(g)), (
        "the parameter moved *along* the gradient. Gradient descent subtracts: "
        "p = p - lr * (...)."
    )


def test_adamw_step_increments_t(ex2):
    fn = ex2.fn("adamw_step_")
    p = torch.randn(3)
    g = torch.randn(3)

    st = _returned_state(
        fn(p, g, _fresh_state(ex2, p), lr=LR, betas=BETAS, eps=EPS, weight_decay=WD),
        "adamw_step_",
    )
    assert _t_of(st, "adamw_step_") == 1, (
        f"after one call t should be 1, got {_t_of(st, 'adamw_step_')}. Increment the "
        f"step counter *before* the bias correction: at t=0 the factor (1 - beta**t) "
        f"is 0 and m_hat would be a division by zero."
    )

    st2 = st
    for _ in range(3):
        st2 = _returned_state(
            fn(p, g, st2, lr=LR, betas=BETAS, eps=EPS, weight_decay=WD), "adamw_step_"
        )
    assert _t_of(st2, "adamw_step_") == 4, (
        f"after 4 calls t should be 4, got {_t_of(st2, 'adamw_step_')}. The counter has "
        f"to keep growing across calls -- the bias correction fades out only because t "
        f"grows."
    )


def test_adamw_step_state_holds_uncorrected_moments(ex2):
    fn = ex2.fn("adamw_step_")
    torch.manual_seed(0)
    p = torch.randn(4, 3)
    grad_seq = _grad_seq([(4, 3)], n_steps=3, seed=11)
    (ref,), opt = _torch_adamw([p], grad_seq)
    ref_state = opt.state[list(opt.state.keys())[0]]

    state = _fresh_state(ex2, p)
    for (g,) in grad_seq:
        state = _returned_state(
            fn(p, g, state, lr=LR, betas=BETAS, eps=EPS, weight_decay=WD), "adamw_step_"
        )

    assert torch.allclose(state.m, ref_state["exp_avg"], rtol=1e-4, atol=1e-6), (
        "the stored m does not match torch's exp_avg. Store the *raw* EMA in the state "
        "and keep the bias-corrected m_hat as a local value: writing m_hat back into "
        "the state corrupts every later step."
    )
    assert torch.allclose(state.v, ref_state["exp_avg_sq"], rtol=1e-4, atol=1e-6), (
        "the stored v does not match torch's exp_avg_sq. v is the EMA of grad**2 "
        "(element-wise square, not the squared norm), stored uncorrected."
    )


def test_adamw_step_updates_param_in_place(ex2):
    fn = ex2.fn("adamw_step_")
    p = torch.randn(3, 5)
    before = p.clone()
    ptr = p.data_ptr()

    fn(p, torch.randn(3, 5), _fresh_state(ex2, p), lr=LR, betas=BETAS, eps=EPS, weight_decay=WD)

    assert not torch.equal(p, before), (
        "the caller's tensor is unchanged. `p = p - lr * ...` only rebinds the local "
        "name inside the function; an in-place update needs an in-place op "
        "(p -= ..., p.add_(...), p.addcdiv_(...)) so the model actually sees the new "
        "weights."
    )
    assert p.data_ptr() == ptr, (
        "p now points at different storage, so any view of it (and any optimizer or "
        "module still holding the original tensor) kept the old values. Write into the "
        "existing storage rather than rebinding p.data."
    )


def test_adamw_step_does_not_modify_grad(ex2):
    fn = ex2.fn("adamw_step_")
    p = torch.randn(4, 2)
    g = torch.randn(4, 2)
    g_before = g.clone()

    fn(p, g, _fresh_state(ex2, p), lr=LR, betas=BETAS, eps=EPS, weight_decay=WD)

    assert torch.equal(g, g_before), (
        "the gradient tensor was modified. In-place helpers are seductive here "
        "(`grad.add_(wd*p)`, `grad.pow_(2)`), but the caller owns that tensor -- it is "
        "p.grad, and the next backward pass accumulates into it. Compute into new "
        "tensors, or into m/v, instead."
    )


def test_adamw_step_handles_arbitrary_shapes(ex2):
    fn = ex2.fn("adamw_step_")
    torch.manual_seed(0)
    p = torch.randn(2, 3, 4)
    grad_seq = _grad_seq([(2, 3, 4)], n_steps=3, seed=5)
    (ref,), _ = _torch_adamw([p], grad_seq)

    state = _fresh_state(ex2, p)
    for (g,) in grad_seq:
        state = _returned_state(
            fn(p, g, state, lr=LR, betas=BETAS, eps=EPS, weight_decay=WD), "adamw_step_"
        )

    assert torch.allclose(p, ref, rtol=1e-4, atol=1e-5), (
        "the update is wrong for a 3-D parameter although it may work for a matrix. "
        "Every operation in AdamW is element-wise, so the code should never mention a "
        "dimension, a row or a loop over indices."
    )


def test_adamw_step_works_on_a_parameter_that_requires_grad(ex2):
    fn = ex2.fn("adamw_step_")
    p = nn.Parameter(torch.randn(3, 3))
    before = p.detach().clone()
    g = torch.randn(3, 3)

    try:
        fn(p, g, _fresh_state(ex2, p), lr=LR, betas=BETAS, eps=EPS, weight_decay=WD)
    except RuntimeError as e:
        pytest.fail(
            f"updating a real nn.Parameter raised: {e}\n"
            f"Autograd refuses in-place writes to a leaf that requires grad, and every "
            f"parameter you will ever optimize is exactly that. Every optimizer solves "
            f"it the same way: perform the update inside `with torch.no_grad():`."
        )

    assert not torch.equal(p.detach(), before), "the parameter was not updated at all."
    assert p.requires_grad, (
        "the parameter came back with requires_grad=False -- it can never be trained "
        "again. Use torch.no_grad() around the update instead of switching the flag off."
    )
    assert p.grad_fn is None and p.is_leaf, (
        "the parameter is now a non-leaf node of an autograd graph: the update was "
        "recorded by autograd. Wrap the arithmetic in torch.no_grad()."
    )


# ------------------------------------------------------- adamw_step_many_ --


def test_adamw_step_many_matches_torch_adamw(ex2):
    fn = ex2.fn("adamw_step_many_")
    torch.manual_seed(0)
    shapes = [(3, 4), (5,), (2, 2, 2)]
    params = [torch.randn(s) for s in shapes]
    grad_seq = _grad_seq(shapes, n_steps=4, seed=99)
    refs, _ = _torch_adamw(params, grad_seq)

    states = [_fresh_state(ex2, p) for p in params]
    for grads in grad_seq:
        states = fn(params, grads, states, lr=LR, betas=BETAS, eps=EPS, weight_decay=WD)
        assert states is not None, (
            "adamw_step_many_ returned None. The per-parameter states have to be handed "
            "back so the next call can continue the moving averages."
        )

    for i, (p, ref) in enumerate(zip(params, refs)):
        assert torch.allclose(p, ref, rtol=1e-4, atol=1e-5), (
            f"params[{i}] (shape {tuple(p.shape)}) does not match torch.optim.AdamW "
            f"after 4 steps (max |diff| = {float((p - ref).abs().max()):.3e}). Each "
            f"parameter must be paired with *its own* grad and *its own* state -- "
            f"zip(params, grads, states) rather than a shared state."
        )


def test_adamw_step_many_returns_all_states(ex2):
    fn = ex2.fn("adamw_step_many_")
    params = [torch.randn(2, 2), torch.randn(3)]
    grads = [torch.randn_like(p) for p in params]
    states = [_fresh_state(ex2, p) for p in params]

    out = fn(params, grads, states, lr=LR, betas=BETAS, eps=EPS, weight_decay=WD)

    assert out is not None, "adamw_step_many_ must return the list of updated states."
    assert len(out) == len(params), (
        f"got {len(out)} states back for {len(params)} parameters. Return one state per "
        f"parameter, in the same order."
    )
    for i, st in enumerate(out):
        assert _t_of(st, "adamw_step_many_") == 1, (
            f"state {i} still has t={_t_of(st, 'adamw_step_many_')} after one call. "
            f"Every parameter takes a step, so every step counter advances."
        )


def test_adamw_step_many_updates_every_param_in_place(ex2):
    fn = ex2.fn("adamw_step_many_")
    params = [torch.randn(2, 3), torch.randn(4), torch.randn(1, 1)]
    before = [p.clone() for p in params]
    ptrs = [p.data_ptr() for p in params]
    grads = [torch.randn_like(p) for p in params]

    fn(params, grads, [_fresh_state(ex2, p) for p in params],
       lr=LR, betas=BETAS, eps=EPS, weight_decay=WD)

    for i, (p, b, ptr) in enumerate(zip(params, before, ptrs)):
        assert not torch.equal(p, b), (
            f"params[{i}] was not modified. Rebuilding a new list of tensors leaves the "
            f"caller's parameters untouched -- update each one in place, the way "
            f"adamw_step_ does."
        )
        assert p.data_ptr() == ptr, (
            f"params[{i}] points at new storage; the model still holds the old tensor."
        )


def test_adamw_step_many_does_not_modify_grads(ex2):
    fn = ex2.fn("adamw_step_many_")
    params = [torch.randn(2, 3), torch.randn(4)]
    grads = [torch.randn_like(p) for p in params]
    before = [g.clone() for g in grads]

    fn(params, grads, [_fresh_state(ex2, p) for p in params],
       lr=LR, betas=BETAS, eps=EPS, weight_decay=WD)

    for i, (g, b) in enumerate(zip(grads, before)):
        assert torch.equal(g, b), (
            f"grads[{i}] was modified in place. Those tensors are the model's .grad "
            f"buffers; the training loop reuses them."
        )


# ------------------------------------------------------------ train_step_mse --


def _tiny_problem(seed=0):
    torch.manual_seed(seed)
    model = nn.Linear(4, 3)
    x = torch.randn(16, 4)
    y = torch.randn(16, 3)
    return model, (x, y)


def test_train_step_mse_returns_python_float(ex2):
    fn = ex2.fn("train_step_mse")
    model, batch = _tiny_problem()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)

    loss = fn(model, batch, opt)

    assert isinstance(loss, float), (
        f"got {type(loss).__name__}, but the signature promises a float. Returning the "
        f"loss *tensor* keeps the whole autograd graph of that step alive; a training "
        f"loop that appends it to a list leaks memory for the entire run. Detach the "
        f"number out of the tensor."
    )
    assert math.isfinite(loss), f"the returned loss is {loss}."


def test_train_step_mse_returns_the_loss_before_the_update(ex2):
    fn = ex2.fn("train_step_mse")
    model, batch = _tiny_problem()
    x, y = batch
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    with torch.no_grad():
        expected = float(F.mse_loss(model(x), y))

    loss = fn(model, batch, opt)

    assert abs(loss - expected) <= 1e-4 * max(1.0, abs(expected)), (
        f"returned {loss:.6f}, expected {expected:.6f} -- the mean-squared error of the "
        f"model *as it was when the step began*.\n"
        f"Two things produce this: reporting the loss after optimizer.step() (report the "
        f"forward pass you actually backpropagated), or a different reduction -- "
        f"F.mse_loss / nn.MSELoss average over all elements by default."
    )


def test_train_step_mse_updates_the_parameters(ex2):
    fn = ex2.fn("train_step_mse")
    model, batch = _tiny_problem()
    before = [p.detach().clone() for p in model.parameters()]
    opt = torch.optim.SGD(model.parameters(), lr=0.1)

    fn(model, batch, opt)

    changed = [not torch.equal(p.detach(), b) for p, b in zip(model.parameters(), before)]
    assert all(changed), (
        f"{changed.count(False)} of {len(changed)} parameter tensors are unchanged. The "
        f"step needs all four moves, in this order: zero the grads, backward, "
        f"optimizer.step(). Calling zero_grad() *after* backward() wipes the gradients "
        f"just before they would be used, and the step becomes a no-op."
    )


def test_train_step_mse_loss_decreases(ex2):
    fn = ex2.fn("train_step_mse")
    model, batch = _tiny_problem()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)

    losses = [fn(model, batch, opt) for _ in range(6)]

    assert losses[-1] < losses[0], (
        f"repeating the same batch 6 times did not lower the loss: "
        f"{[round(l, 4) for l in losses]}. Descent means subtracting the gradient -- if "
        f"the loss climbs, check that you backpropagate the loss itself (not its "
        f"negation) and that nothing detaches the graph before backward().\n"
        f"A loss that explodes instead points at the reduction: a 'sum' MSE is "
        f"batch*features times larger than the default 'mean' one, and it turns a "
        f"perfectly sane lr into a divergent one."
    )


def test_train_step_mse_zeroes_gradients(ex2):
    fn = ex2.fn("train_step_mse")
    model, batch = _tiny_problem()
    twin, _ = _tiny_problem()
    twin.load_state_dict(model.state_dict())
    # a leftover gradient from an imaginary previous step
    for p in model.parameters():
        p.grad = torch.full_like(p, 5.0)

    fn(model, batch, torch.optim.SGD(model.parameters(), lr=0.1))
    fn(twin, batch, torch.optim.SGD(twin.parameters(), lr=0.1))

    for (n, p), q in zip(model.named_parameters(), twin.parameters()):
        assert torch.allclose(p.detach(), q.detach(), atol=1e-6), (
            f"'{n}' ended up somewhere else than in the run that started with clean "
            f"gradients (max |diff| = {float((p - q).abs().max()):.3e}).\n"
            f"backward() *accumulates* into .grad, so a stale gradient from the previous "
            f"step is still sitting there and gets added to this one. Clear it with "
            f"optimizer.zero_grad() before the forward pass."
        )


def test_train_step_mse_leaves_model_in_train_mode(ex2):
    fn = ex2.fn("train_step_mse")
    model, batch = _tiny_problem()
    model.eval()

    fn(model, batch, torch.optim.SGD(model.parameters(), lr=0.1))

    assert model.training, (
        "the model is still in eval mode after a training step. Step 1 of the recipe is "
        "model.train(): with a Dropout or BatchNorm in the network, training in eval "
        "mode silently trains a different model than the one you think."
    )


# ------------------------------------------------------------ fan_in_fan_out --


def test_fan_in_fan_out_linear_weight(ex2):
    fn = ex2.fn("fan_in_fan_out")
    w = torch.randn(7, 3)  # nn.Linear(3, 7).weight -> (out_features, in_features)
    before = w.clone()

    out = fn(w)

    assert isinstance(out, (tuple, list)) and len(out) == 2, (
        f"expected a (fan_in, fan_out) pair, got {out!r}. Return both numbers, in that "
        f"order."
    )
    fan_in, fan_out = int(out[0]), int(out[1])
    assert (fan_in, fan_out) == (3, 7), (
        f"for a weight of shape (out_features, in_features) = (7, 3) the answer is "
        f"(fan_in, fan_out) = (3, 7), got ({fan_in}, {fan_out}). A Linear layer stores "
        f"its weight transposed relative to how it is applied: y = x @ W.T, so the "
        f"*second* axis counts the incoming connections. Returning them the other way "
        f"round is invisible on a square weight and wrong everywhere else."
    )
    assert torch.equal(w, before), "fan_in_fan_out must not modify the weight."


def test_fan_in_fan_out_other_shape(ex2):
    fn = ex2.fn("fan_in_fan_out")
    out = fn(torch.randn(2, 9))
    assert (int(out[0]), int(out[1])) == (9, 2), (
        f"for shape (2, 9) the answer is (9, 2), got {tuple(int(v) for v in out)}. Read "
        f"both numbers off weight.shape -- do not assume a square matrix or hardcode."
    )


def test_fan_in_fan_out_returns_ints(ex2):
    fn = ex2.fn("fan_in_fan_out")
    fan_in, fan_out = fn(torch.randn(5, 2))
    assert isinstance(fan_in, int) and isinstance(fan_out, int), (
        f"got ({type(fan_in).__name__}, {type(fan_out).__name__}); the signature says "
        f"tuple[int, int]. The entries of weight.shape are already Python ints -- "
        f"wrapping them in tensors makes downstream formulas return tensors too."
    )


# ---------------------------------------------------------- xavier_uniform_ --


def test_xavier_uniform_is_in_place_and_returns_the_tensor(ex2):
    fn = ex2.fn("xavier_uniform_")
    w = torch.zeros(64, 32)
    ptr = w.data_ptr()

    out = fn(w)

    assert torch.count_nonzero(w) > 0, (
        "the caller's tensor is still all zeros. The trailing underscore in the name is "
        "PyTorch's convention for 'modifies its argument': fill w itself (w.uniform_(...) "
        "or w.copy_(...)), do not build a new tensor and return it."
    )
    assert out is not None and out.data_ptr() == ptr, (
        "return the very tensor you filled -- that is what nn.init.xavier_uniform_ does, "
        "and it is what makes `w = xavier_uniform_(torch.empty(4, 4))` work."
    )


def test_xavier_uniform_bound_matches_formula(ex2):
    fn = ex2.fn("xavier_uniform_")
    for shape in [(512, 256), (128, 64)]:
        w = torch.zeros(*shape)
        fn(w)
        fan_in, fan_out = shape[1], shape[0]
        bound = math.sqrt(6.0 / (fan_in + fan_out))
        _uniform_bound_report(
            w, bound, f"xavier_uniform_ on {shape}",
            f"gain * sqrt(6 / (fan_in + fan_out)) with fan_in={fan_in}, fan_out={fan_out}",
        )


def test_xavier_uniform_honours_gain(ex2):
    fn = ex2.fn("xavier_uniform_")
    shape = (512, 256)
    gain = 2.5
    w = torch.zeros(*shape)
    fn(w, gain=gain)
    bound = gain * math.sqrt(6.0 / (shape[1] + shape[0]))
    _uniform_bound_report(
        w, bound, f"xavier_uniform_(gain={gain})",
        "gain multiplies the whole bound; it is not an additive or ignored knob",
    )


# --------------------------------------------------------- kaiming_uniform_ --


def test_kaiming_uniform_is_in_place_and_returns_the_tensor(ex2):
    fn = ex2.fn("kaiming_uniform_")
    w = torch.zeros(64, 32)
    ptr = w.data_ptr()

    out = fn(w)

    assert torch.count_nonzero(w) > 0, (
        "the caller's tensor is still all zeros -- an init_ function fills the tensor it "
        "is given rather than returning a fresh one."
    )
    assert out is not None and out.data_ptr() == ptr, (
        "return the tensor you just filled (the nn.init convention)."
    )


def test_kaiming_uniform_bound_matches_formula(ex2):
    fn = ex2.fn("kaiming_uniform_")
    # The transposed pair is the point: Kaiming depends on fan_in ALONE, so these two
    # shapes must come out with different bounds.
    for shape in [(512, 256), (256, 512)]:
        w = torch.zeros(*shape)
        fn(w)
        fan_in = shape[1]
        bound = math.sqrt(3.0) * math.sqrt(2.0) / math.sqrt(fan_in)
        _uniform_bound_report(
            w, bound, f"kaiming_uniform_ on {shape}",
            f"sqrt(3) * gain / sqrt(fan_in) with gain=sqrt(2) for relu and "
            f"fan_in={fan_in} -- fan_out plays no part, and dropping the sqrt(2) gain "
            f"(the correction for ReLU zeroing half the units) shrinks the bound by 1.41",
        )


def test_kaiming_uniform_accepts_explicit_relu(ex2):
    fn = ex2.fn("kaiming_uniform_")
    w = torch.zeros(256, 128)
    fn(w, nonlinearity="relu")
    bound = math.sqrt(3.0) * math.sqrt(2.0) / math.sqrt(128)
    _uniform_bound_report(
        w, bound, 'kaiming_uniform_(nonlinearity="relu")',
        "the default nonlinearity is already 'relu', so passing it explicitly must not "
        "change anything",
    )


# ------------------------------------------------------------- init_linear_ --


def _linear(in_f=256, out_f=512):
    layer = nn.Linear(in_f, out_f)
    with torch.no_grad():
        layer.bias.fill_(3.0)  # a bias that must be visibly zeroed
    return layer


def test_init_linear_returns_the_layer(ex2):
    fn = ex2.fn("init_linear_")
    layer = _linear(8, 4)

    out = fn(layer)

    assert out is layer, (
        "return the same layer you initialized (in-place helpers return their argument, "
        "so `model = init_linear_(nn.Linear(8, 4))` reads naturally). Returning None or "
        "a fresh nn.Linear breaks that."
    )


@pytest.mark.parametrize("scheme", ["xavier", "kaiming_relu", "zero"])
def test_init_linear_zeroes_the_bias(ex2, scheme):
    fn = ex2.fn("init_linear_")
    layer = _linear(8, 4)

    fn(layer, scheme=scheme)

    assert torch.count_nonzero(layer.bias) == 0, (
        f"scheme='{scheme}': the bias is still {layer.bias.detach().tolist()}. The "
        f"markdown says the bias is always zeroed unless told otherwise -- and it has to "
        f"happen for every scheme, not only inside the 'zero' branch."
    )


def test_init_linear_xavier_scheme(ex2):
    fn = ex2.fn("init_linear_")
    layer = _linear(256, 512)

    fn(layer, scheme="xavier")

    bound = math.sqrt(6.0 / (256 + 512))
    _uniform_bound_report(
        layer.weight.detach(), bound, "init_linear_(scheme='xavier')",
        "gain * sqrt(6 / (fan_in + fan_out)) for a (512, 256) weight",
    )


def test_init_linear_kaiming_scheme(ex2):
    fn = ex2.fn("init_linear_")
    layer = _linear(256, 512)

    fn(layer, scheme="kaiming_relu")

    bound = math.sqrt(3.0) * math.sqrt(2.0) / math.sqrt(256)
    _uniform_bound_report(
        layer.weight.detach(), bound, "init_linear_(scheme='kaiming_relu')",
        "sqrt(3)*sqrt(2)/sqrt(fan_in) for a (512, 256) weight. The Xavier bound for this "
        "same layer is 0.088 and the Kaiming one 0.153, so a scheme argument that is "
        "read but never branched on shows up right here",
    )


def test_init_linear_zero_scheme(ex2):
    fn = ex2.fn("init_linear_")
    layer = _linear(8, 4)

    fn(layer, scheme="zero")

    assert torch.count_nonzero(layer.weight) == 0, (
        "scheme='zero' must leave the weight exactly 0 (a useful debugging baseline, "
        "even though a real net with zero weights can never break symmetry)."
    )


def test_init_linear_keeps_the_same_parameter_objects(ex2):
    fn = ex2.fn("init_linear_")
    layer = _linear(8, 4)
    w_obj, b_obj = layer.weight, layer.bias

    fn(layer, scheme="xavier")

    assert layer.weight is w_obj and layer.bias is b_obj, (
        "init_linear_ replaced layer.weight / layer.bias with brand-new Parameters. An "
        "optimizer built before this call still points at the old tensors and would "
        "train nothing. Write into the existing parameters instead (under "
        "torch.no_grad(), since they are leaves that require grad)."
    )
    assert layer.weight.requires_grad and layer.bias.requires_grad, (
        "the parameters came back with requires_grad=False -- the layer can no longer be "
        "trained. torch.no_grad() around the init is the right tool; turning the flag "
        "off is not."
    )
    assert layer.weight.grad_fn is None and layer.weight.is_leaf, (
        "layer.weight is now part of an autograd graph, so the initialization was "
        "recorded as a differentiable operation. Do it under torch.no_grad()."
    )
