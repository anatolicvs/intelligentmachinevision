"""Gradient check of the gated delta rule on this GPU: the fla chunk kernel against a float32 reference (ours).

    CUDA_VISIBLE_DEVICES=0 python -m vla.sagevla_a2.check_fla --out check_fla.json

The 24 linear-attention layers of Qwen3.5 call `fla.ops.gated_delta_rule.chunk_gated_delta_rule` (Transformers
`modeling_qwen3_5.py`, after `repeat_interleave` of q and k to the 32 value heads). On Hopper GPUs with Triton >=
3.4, flash-linear-attention 0.5.0 refuses the Triton backward (`fla/ops/common/chunk_o.py:715`, fla issue #640:
wrong results) and uses its TileLang backend when the `tilelang` package is present. This check runs the forward
and backward pass of the kernel in bfloat16 and compares the output and the gradients with
`naive_recurrent_gated_delta_rule` (float32, the reference of fla). Shapes: Qwen3.5-4B heads (128 x 128).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys


def relative_error(a, b) -> float:
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12))


def run(seq_len: int = 512, heads: int = 4, dim: int = 128, seed: int = 0) -> dict:
    import torch
    import torch.nn.functional as F
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from fla.ops.gated_delta_rule.naive import naive_recurrent_gated_delta_rule
    from fla.utils import IS_NVIDIA_HOPPER, TRITON_ABOVE_3_4_0

    torch.manual_seed(seed)
    dev = torch.device("cuda")
    shape = (1, seq_len, heads, dim)
    q0, k0, v0 = (torch.randn(shape, device=dev) for _ in range(3))
    g0 = F.logsigmoid(torch.randn(1, seq_len, heads, device=dev))       # log decay < 0, as the model's gate
    beta0 = torch.sigmoid(torch.randn(1, seq_len, heads, device=dev))
    do = torch.randn(shape, device=dev)

    def grads(fn, dtype):
        xs = [t.detach().to(dtype).requires_grad_(True) for t in (q0, k0, v0, g0, beta0)]
        q, k, v, g, beta = xs
        out = fn(F.normalize(q, dim=-1), F.normalize(k, dim=-1), v, g, beta)
        (out.float() * do).sum().backward()
        return out.detach(), [x.grad.detach() for x in xs]

    out_k, g_k = grads(lambda q, k, v, g, beta: chunk_gated_delta_rule(q, k, v, g, beta)[0], torch.bfloat16)
    out_r, g_r = grads(lambda q, k, v, g, beta: naive_recurrent_gated_delta_rule(q, k, v, beta, g)[0], torch.float32)
    names = ("q", "k", "v", "g", "beta")
    try:
        import tilelang
        tl = tilelang.__version__
    except ImportError:
        tl = None
    return {"gpu": torch.cuda.get_device_name(0), "hopper": bool(IS_NVIDIA_HOPPER),
            "triton_above_3_4": bool(TRITON_ABOVE_3_4_0), "tilelang": tl, "seq_len": seq_len, "heads": heads,
            "dim": dim, "output_rel_error": round(relative_error(out_k, out_r), 5),
            "grad_rel_error": {n: round(relative_error(a, b), 5) for n, a, b in zip(names, g_k, g_r)}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=pathlib.Path)
    parser.add_argument("--max-error", type=float, default=0.05, help="largest relative error that passes")
    args = parser.parse_args()
    r = run()
    worst = max([r["output_rel_error"], *r["grad_rel_error"].values()])
    r["max_error"], r["passed"] = args.max_error, worst <= args.max_error
    print(json.dumps(r), flush=True)
    if args.out:
        args.out.write_text(json.dumps(r, indent=1) + "\n")
    return 0 if r["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
