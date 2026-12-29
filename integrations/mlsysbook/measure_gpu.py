"""Single-GPU measurements that back the interactive_math/mlsys notebooks.

    python -m integrations.mlsysbook.measure_gpu roofline --out results/roofline.json
    python -m integrations.mlsysbook.measure_gpu memory   --out results/train_memory.json
    python -m integrations.mlsysbook.measure_gpu quant    --out results/quantization.json --text FILE
    python -m integrations.mlsysbook.measure_gpu serving  --out results/serving.json

Each command times real kernels on one GPU and writes one results file. The models that these numbers
test are in models.py; the book sections are named in the README of this folder.

roofline  copy and triad kernels for the memory roof, GEMMs from M = 1 to 8192 for the slope and the compute roof
memory    peak memory of one training step of an MLP: optimizer state, batch size, activation checkpointing
quant     post-training quantization of a trained character transformer: weight error and validation loss
serving   batch latency T(b) of a policy MLP and a transformer, then a real-time queue with Poisson arrivals
"""

import argparse
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import models
from .common import run_meta, tensorboard_writer, time_cuda, write_json

DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}


# ----------------------------------------------------------------------------------------------------- roofline
def measure_roofline(args):
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rows = []
    # Memory roof: one read and one write of a large array (copy), and a = b + s c (triad).
    n = args.stream_elems
    for name in ("fp32", "fp16"):
        dt = DTYPES[name]
        e = torch.tensor([], dtype=dt).element_size()
        x, y, z = (torch.rand(n, device=dev).to(dt) for _ in range(3))
        t = time_cuda(lambda: y.copy_(x), reps=args.reps)
        rows.append({"op": "copy", "dtype": name, "flops": 0.0, "bytes": 2.0 * n * e, **t})
        t = time_cuda(lambda: torch.add(y, z, alpha=2.0, out=x), reps=args.reps)
        rows.append({"op": "triad", "dtype": name, "flops": 2.0 * n, "bytes": 3.0 * n * e, **t})
        del x, y, z
    # Slope and compute roof: C = A B with A of M x K and B of K x N, for growing M.
    for name in args.gemm_dtypes:
        dt = DTYPES[name]
        e = torch.tensor([], dtype=dt).element_size()
        k = nn_ = args.gemm_k
        b = torch.randn(k, nn_, device=dev).to(dt)
        for m in args.gemm_m:
            a = torch.randn(m, k, device=dev).to(dt)
            c = torch.empty(m, nn_, device=dev, dtype=dt)
            t = time_cuda(lambda: torch.matmul(a, b, out=c), reps=args.reps)
            rows.append({"op": "gemm", "dtype": name, "m": m, "n": nn_, "k": k, "flops": 2.0 * m * nn_ * k,
                         "bytes": float(e * (m * k + k * nn_ + m * nn_)), **t})
            del a, c
        del b
        torch.cuda.empty_cache()
    for r in rows:
        sec = r["median_ms"] / 1e3
        r["intensity_flop_per_byte"] = r["flops"] / r["bytes"]
        r["tflops"] = r["flops"] / sec / 1e12
        r["bandwidth_gb_s"] = r["bytes"] / sec / 1e9
    copy_bw = max(r["bandwidth_gb_s"] for r in rows if r["op"] == "copy")
    peaks = {name: max(r["tflops"] for r in rows if r["op"] == "gemm" and r["dtype"] == name) for name in args.gemm_dtypes}
    for r in rows:
        if r["op"] == "gemm":
            roof = models.roofline_attainable(peaks[r["dtype"]] * 1e12, copy_bw * 1e9, r["intensity_flop_per_byte"])
            r["roofline_model_tflops"] = roof / 1e12
            r["fraction_of_model"] = r["tflops"] / r["roofline_model_tflops"]
    out = {"meta": run_meta("roofline", dev), "settings": {"stream_elems": n, "gemm_k": args.gemm_k, "tf32": False},
           "measured": {"copy_bandwidth_gb_s": copy_bw, "peak_tflops": peaks,
                        "ridge_flop_per_byte": {k: v * 1e12 / (copy_bw * 1e9) for k, v in peaks.items()}},
           "rows": rows}
    write_json(args.out, out)


# ------------------------------------------------------------------------------------------------------- memory
def mlp(width, layers, bias=True):
    """L blocks of Linear(width, width) -> ReLU, each block one nn.Sequential."""
    return nn.Sequential(*[nn.Sequential(nn.Linear(width, width, bias=bias), nn.ReLU()) for _ in range(layers)])


def forward_checkpointed(model, x, segments):
    """Split the blocks into `segments` groups; keep only the input of each group for backward.

    Every group, the last one included, is recomputed in backward (Chen et al. 2016, sqrt(L) schedule).
    """
    blocks = list(model)
    size = len(blocks) // segments
    h = x
    for g in range(segments):
        group = nn.Sequential(*blocks[g * size : (g + 1) * size])
        h = torch.utils.checkpoint.checkpoint(group, h, use_reentrant=False)
    return h


def train_step_memory(model, opt, x, segments=0):
    """One step. Returns bytes before the step, bytes after the forward pass, peak bytes of forward and backward,
    peak bytes of the whole step (the optimizer update included), step time in ms."""
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    y = forward_checkpointed(model, x, segments) if segments else model(x)
    loss = y.pow(2).mean()
    torch.cuda.synchronize()
    after_forward = torch.cuda.memory_allocated()
    loss.backward()
    torch.cuda.synchronize()
    peak_fwd_bwd = torch.cuda.max_memory_allocated()
    opt.step()
    opt.zero_grad(set_to_none=False)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1e3
    return before, after_forward, peak_fwd_bwd, torch.cuda.max_memory_allocated(), ms


def measure_memory(args):
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(0)
    writer = tensorboard_writer("mlsysbook", f"train_memory_{run_meta('x')['job']}")
    rows, ckpt_rows = [], []
    d, layers = args.width, args.layers
    step = 0
    for opt_name in ("sgd", "momentum", "adam"):
        model = mlp(d, layers).to(dev)
        params = sum(p.numel() for p in model.parameters())
        if opt_name == "sgd":
            opt = torch.optim.SGD(model.parameters(), lr=1e-6)
        elif opt_name == "momentum":
            opt = torch.optim.SGD(model.parameters(), lr=1e-6, momentum=0.9)
        else:
            opt = torch.optim.Adam(model.parameters(), lr=1e-6)
        for b in args.batches:
            x = torch.randn(b, d, device=dev)
            train_step_memory(model, opt, x)  # first step allocates gradients and optimizer state
            vals = [train_step_memory(model, opt, x) for _ in range(args.steps)]
            before, after_fwd, peak_fb, peak, _ = vals[-1]
            ms = float(np.median([v[4] for v in vals]))
            input_bytes = x.numel() * x.element_size()
            row = {"optimizer": opt_name, "batch": b, "params": params, "width": d, "layers": layers,
                   "input_bytes": input_bytes, "persistent_bytes": before - input_bytes, "peak_bytes": peak,
                   "saved_after_forward_bytes": after_fwd - before, "activation_peak_bytes": peak_fb - before,
                   "step_peak_over_persistent_bytes": peak - before,
                   "step_ms": ms, "flops_per_step": 6.0 * params * b,
                   "model_persistent_bytes": models.training_state_bytes(params, opt_name, 4),
                   "model_activation_bytes": models.mlp_saved_activation_bytes(b, d, layers, 4)}
            row["achieved_tflops"] = row["flops_per_step"] / (ms / 1e3) / 1e12
            rows.append(row)
            if writer:
                writer.add_scalar(f"memory/{opt_name}_peak_gib", peak / 2**30, b)
                writer.add_scalar(f"memory/{opt_name}_step_ms", ms, b)
            step += 1
            print(f"[memory] {opt_name} b={b} persistent={before / 2**30:.2f} GiB peak={peak / 2**30:.2f} GiB "
                  f"step={ms:.1f} ms", flush=True)
            del x
        del model, opt
        torch.cuda.empty_cache()
    # Activation checkpointing: segments s of the layer stack, Adam, one batch size.
    model = mlp(d, args.ckpt_layers).to(dev)
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=1e-6)
    x = torch.randn(args.ckpt_batch, d, device=dev)
    for s in [0] + [s for s in args.segments if args.ckpt_layers % s == 0]:
        train_step_memory(model, opt, x, segments=s)
        vals = [train_step_memory(model, opt, x, segments=s) for _ in range(args.steps)]
        before, after_fwd, peak_fb, peak, _ = vals[-1]
        ms = float(np.median([v[4] for v in vals]))
        ckpt_rows.append({"segments": s, "layers": args.ckpt_layers, "batch": args.ckpt_batch, "width": d, "params": params,
                          "tensor_bytes": args.ckpt_batch * d * 4, "saved_after_forward_bytes": after_fwd - before,
                          "activation_peak_bytes": peak_fb - before, "step_ms": ms,
                          "model_units": models.checkpoint_activation_units(args.ckpt_layers, s)})
        print(f"[memory] checkpoint segments={s} activation peak={(peak_fb - before) / 2**30:.3f} GiB step={ms:.1f} ms",
              flush=True)
    if writer:
        writer.close()
    write_json(args.out, {"meta": run_meta("train_memory", dev),
                          "settings": {"width": d, "layers": layers, "dtype": "fp32", "tf32_matmul": True,
                                       "loss": "mean of squared outputs", "steps_timed": args.steps},
                          "rows": rows, "checkpointing": ckpt_rows})


# -------------------------------------------------------------------------------------------- char transformer
class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.fc1, self.fc2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
        self.heads = heads

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(d, dim=2)
        q, k, v = (z.view(b, t, self.heads, d // self.heads).transpose(1, 2) for z in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, t, d)
        x = x + self.proj(a)
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class CharGPT(nn.Module):
    """A small decoder-only transformer over characters (own code, after Vaswani et al. 2017)."""

    def __init__(self, vocab, d=384, layers=6, heads=6, ctx=256):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.ln, self.head = nn.LayerNorm(d), nn.Linear(d, vocab)

    def forward(self, idx):
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1], device=idx.device))
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.ln(x))


def char_data(path, split=0.9):
    text = open(path, encoding="utf-8").read()
    chars = sorted(set(text))
    ids = torch.tensor([chars.index(c) for c in text], dtype=torch.long)
    cut = int(split * len(ids))
    return ids[:cut], ids[cut:], len(chars)


def batches(data, ctx, batch, gen):
    i = torch.randint(0, len(data) - ctx - 1, (batch,), generator=gen)
    x = torch.stack([data[j : j + ctx] for j in i])
    y = torch.stack([data[j + 1 : j + ctx + 1] for j in i])
    return x, y


@torch.no_grad()
def eval_loss(model, data, ctx, batch, n, dev, seed=1234):
    gen = torch.Generator().manual_seed(seed)  # the same validation batches for every variant
    total = 0.0
    for _ in range(n):
        x, y = batches(data, ctx, batch, gen)
        logits = model(x.to(dev))
        total += F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.to(dev).reshape(-1)).item()
    return total / n


def save_char_checkpoint(model, args, train, val, vocab, train_s):
    """Keep the trained FP32 weights for the backup: weights, config with the alphabet, and the validation loss.

    Folder: --ckpt-dir, default $MLSYSBOOK_ROOT/checkpoints/<job>/char_gpt ($MLSYSBOOK_ROOT defaults to
    $IMV_DATA/mlsysbook). Inputs: tiny Shakespeare (public domain) and this file (Apache-2.0).
    """
    import json
    import os
    import pathlib

    root = os.environ.get("MLSYSBOOK_ROOT") or os.path.join(os.environ.get("IMV_DATA", os.path.expanduser("~/imv_data")),
                                                             "mlsysbook")
    out = pathlib.Path(args.ckpt_dir or os.path.join(root, "checkpoints", run_meta("x")["job"], f"char_gpt_seed{args.seed}"))
    out.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out / "model.pt")
    text = open(args.text, encoding="utf-8").read()
    cfg = {"architecture": "CharGPT of integrations/mlsysbook/measure_gpu.py", "vocab": vocab, "alphabet": sorted(set(text)),
           "d": args.d, "layers": args.layers, "heads": args.heads, "ctx": args.ctx, "batch": args.batch,
           "steps": args.steps, "best_step": args.best_step, "seed": args.seed, "lr": args.lr,
           "train_seconds": train_s, "train_chars": int(len(train)),
           "val_chars": int(len(val)), "data": "tiny Shakespeare (public domain), first 90 % train, last 10 % validation",
           "meta": run_meta("char_gpt_checkpoint")}
    (out / "config.json").write_text(json.dumps(cfg, indent=1) + "\n")
    print(f"[quant] checkpoint in {out.name}/ of the checkpoints folder", flush=True)
    return out


def measure_quant(args):
    """Train the character transformer, keep the weights of the step with the lowest validation loss, quantize them.

    The model has 10.8 M parameters for 1 M characters, so it starts to memorize the training text after about
    1,000 steps: the validation loss rises again. The run therefore keeps the best checkpoint (early stopping).
    """
    dev = torch.device("cuda")
    torch.manual_seed(args.seed)
    train, val, vocab = char_data(args.text)
    model = CharGPT(vocab, d=args.d, layers=args.layers, heads=args.heads, ctx=args.ctx).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
    gen = torch.Generator().manual_seed(args.seed)
    writer = tensorboard_writer("mlsysbook", f"char_gpt_{run_meta('x')['job']}_seed{args.seed}")
    best = (math.inf, -1, None)
    curve = []
    t0 = time.time()
    for it in range(args.steps):
        lr = args.lr * min(1.0, (it + 1) / 200) * 0.5 * (1 + math.cos(math.pi * it / args.steps))
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = batches(train, args.ctx, args.batch, gen)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x.to(dev))
            loss = F.cross_entropy(logits.reshape(-1, vocab).float(), y.to(dev).reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if writer and it % 50 == 0:
            writer.add_scalar("train/loss", loss.item(), it)
            writer.add_scalar("train/lr", lr, it)
        if (it + 1) % args.eval_every == 0 or it == args.steps - 1:
            vl = eval_loss(model, val, args.ctx, 64, 8, dev, seed=99)  # other batches than the final evaluation
            model.train()
            curve.append((it + 1, float(loss.item()), vl))
            if vl < best[0]:
                best = (vl, it + 1, {k: v.detach().clone() for k, v in model.state_dict().items()})
            if writer:
                writer.add_scalar("val/loss", vl, it)
            print(f"[quant] step {it + 1} train {loss.item():.3f} val {vl:.3f} ({time.time() - t0:.0f} s)", flush=True)
    model.load_state_dict(best[2])
    args.best_step = best[1]
    args.curve = curve
    print(f"[quant] keep step {best[1]} (validation loss {best[0]:.3f} on 8 batches)", flush=True)
    model.eval()
    train_s = time.time() - t0
    ckpt = save_char_checkpoint(model, args, train, val, vocab, train_s)
    base_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    base_loss = eval_loss(model, val, args.ctx, 64, args.eval_batches, dev)
    linear_names = [n for n, m in model.named_modules() if isinstance(m, nn.Linear)]
    variants = [("int8", "tensor", None), ("int8", "channel", None), ("int4", "tensor", None),
                ("int4", "channel", None), ("int4", "group", 64), ("int3", "channel", None), ("int2", "channel", None)]
    out_rows, layer_rows = [], []
    for bits_name, gran, group in variants:
        bits = int(bits_name[3:])
        model.load_state_dict(base_state)
        sq_err, count, pred, n_scales = 0.0, 0, 0.0, 0
        for name in linear_names:
            w = dict(model.named_modules())[name].weight
            wq, scale = models.fake_quant_symmetric(w.detach().float().cpu().numpy(), bits, gran, group)
            err = wq - w.detach().float().cpu().numpy()
            mse = float(np.mean(err ** 2))
            pred_mse = float(np.mean(models.uniform_rounding_mse(scale)))  # each scale covers equally many weights
            sq_err += mse * w.numel()
            n_scales += int(np.size(scale))
            pred += pred_mse * w.numel()
            count += w.numel()
            layer_rows.append({"bits": bits, "granularity": gran, "group": group, "layer": name, "numel": w.numel(),
                               "mse": mse, "uniform_noise_mse": pred_mse,
                               "weight_var": float(w.detach().float().var().item())})
            with torch.no_grad():
                w.copy_(torch.from_numpy(wq).to(w.device, w.dtype))
        loss = eval_loss(model, val, args.ctx, 64, args.eval_batches, dev)
        out_rows.append({"bits": bits, "granularity": gran, "group": group, "val_loss": loss,
                         "delta_val_loss": loss - base_loss, "weight_mse": sq_err / count,
                         "uniform_noise_mse": pred / count,
                         "n_scales": n_scales, "weight_bytes": models.quantized_weight_bytes(count, bits, n_scales)})
        print(f"[quant] {bits_name} {gran}{'' if group is None else group}: val loss {loss:.4f} "
              f"(fp32 {base_loss:.4f}) weight mse {sq_err / count:.3e}", flush=True)
    if writer:
        writer.close()
    params = sum(p.numel() for p in model.parameters())
    write_json(args.out, {
        "meta": run_meta("quantization", dev),
        "settings": {"d": args.d, "layers": args.layers, "heads": args.heads, "ctx": args.ctx, "batch": args.batch,
                     "steps": args.steps, "lr": args.lr, "train_seconds": train_s, "params": params,
                     "seed": args.seed, "best_step": args.best_step, "eval_every": args.eval_every,
                     "curve_step_train_val": args.curve,
                     "linear_params": int(sum(r["numel"] for r in layer_rows if r["bits"] == 8 and r["granularity"] == "tensor")),
                     "text": "tiny Shakespeare (public domain), 90 % train, 10 % validation",
                     "quantized": "weights of all Linear layers, symmetric, scale = max|w| / (2^(b-1) - 1)",
                     "eval_batches": args.eval_batches},
        "fp32_val_loss": base_loss, "rows": out_rows, "layers": layer_rows})


# ------------------------------------------------------------------------------------------------------ serving
class PolicyMLP(nn.Module):
    def __init__(self, obs=64, hidden=1024, act=16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, act))

    def forward(self, x):
        return self.net(x)


def make_call(name, dev):
    """A callable f(batch) that runs one request batch from host memory to a host result, with sync."""
    torch.manual_seed(0)
    if name == "policy_mlp":
        model = PolicyMLP().to(dev).eval()

        def inputs(b):
            return torch.randn(b, 64).pin_memory()
    else:
        model = CharGPT(65, d=384, layers=6, heads=6, ctx=128).to(dev).eval()

        def inputs(b):
            return torch.randint(0, 65, (b, 128)).pin_memory()

    @torch.no_grad()
    def call(x):
        y = model(x.to(dev, non_blocking=True))
        return y.float().cpu()

    return call, inputs


def batch_latency(call, inputs, batches, reps):
    rows = []
    for b in batches:
        x = inputs(b)
        for _ in range(5):
            call(x)
        torch.cuda.synchronize()
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            call(x)
            ts.append((time.perf_counter() - t0) * 1e3)
        ts = np.array(ts)
        rows.append({"batch": b, "median_ms": float(np.median(ts)), "p99_ms": float(np.percentile(ts, 99)),
                     "mean_ms": float(ts.mean()), "throughput_per_s": float(b * 1e3 / np.median(ts))})
    return rows


def queue_run(call, inputs, lam, n, max_batch, seed):
    """A real-time queue: Poisson arrivals at rate lam (1/s), one worker, take up to max_batch waiting requests."""
    rng = np.random.default_rng(seed)
    arrivals = np.cumsum(rng.exponential(1.0 / lam, n))
    xs = {b: inputs(b) for b in range(1, max_batch + 1)} if max_batch <= 64 else None
    done = np.empty(n)
    start_service = np.empty(n)
    busy = 0.0
    sizes = []
    t_start = time.perf_counter()
    i = 0
    while i < n:
        now = time.perf_counter() - t_start
        if now < arrivals[i]:
            continue  # spin until the next request arrives
        j = i
        while j < n and j - i < max_batch and arrivals[j] <= now:
            j += 1
        b = j - i
        s0 = time.perf_counter() - t_start
        call(xs[b] if xs else inputs(b))
        s1 = time.perf_counter() - t_start
        busy += s1 - s0
        start_service[i:j] = s0
        done[i:j] = s1
        sizes.append(b)
        i = j
    total = done[-1] - arrivals[0]
    w = done - arrivals
    occupancy = models.time_average_occupancy(arrivals, done)
    return {"lambda_per_s": lam, "n": n, "max_batch": max_batch, "mean_latency_ms": float(w.mean() * 1e3),
            "p50_latency_ms": float(np.percentile(w, 50) * 1e3), "p99_latency_ms": float(np.percentile(w, 99) * 1e3),
            "mean_wait_ms": float((start_service - arrivals).mean() * 1e3), "utilization": busy / total,
            "throughput_per_s": n / total, "mean_batch": float(np.mean(sizes)), "occupancy_time_avg": occupancy,
            "little_lambda_w": (n / total) * float(w.mean())}


def measure_serving(args):
    dev = torch.device("cuda")
    out = {"meta": run_meta("serving", dev), "models": {}}
    for name in ("policy_mlp", "char_gpt"):
        call, inputs = make_call(name, dev)
        lat = batch_latency(call, inputs, args.batches, args.reps)
        t0, t1 = models.fit_linear([r["batch"] for r in lat], [r["median_ms"] for r in lat])
        out["models"][name] = {"batch_latency": lat, "fit_t0_ms": t0, "fit_t1_ms": t1}
        print(f"[serving] {name}: T(1) = {lat[0]['median_ms']:.3f} ms, fit T(b) = {t0:.3f} + {t1:.5f} b ms", flush=True)
    # Real-time queue on the transformer: no batching (max batch 1), then dynamic batching (max batch 32).
    call, inputs = make_call("char_gpt", dev)
    s1 = out["models"]["char_gpt"]["batch_latency"][0]["median_ms"] / 1e3
    queue = []
    for rho in args.rhos:
        r = queue_run(call, inputs, rho / s1, args.requests, 1, seed=int(rho * 100))
        r["target_rho"] = rho
        r["service_ms_batch1"] = s1 * 1e3
        queue.append(r)
        print(f"[serving] max batch 1, rho {rho}: mean {r['mean_latency_ms']:.2f} ms, p99 {r['p99_latency_ms']:.2f} ms, "
              f"util {r['utilization']:.2f}, L {r['occupancy_time_avg']:.2f} vs lambda W {r['little_lambda_w']:.2f}",
              flush=True)
    for mult in args.batch_loads:
        r = queue_run(call, inputs, mult / s1, args.requests, 32, seed=int(mult * 1000))
        r["load_over_batch1_capacity"] = mult
        r["service_ms_batch1"] = s1 * 1e3
        queue.append(r)
        print(f"[serving] max batch 32, load {mult} x 1/T(1): mean {r['mean_latency_ms']:.2f} ms, "
              f"mean batch {r['mean_batch']:.1f}, throughput {r['throughput_per_s']:.0f}/s", flush=True)
    out["queue"] = queue
    out["settings"] = {"policy_mlp": "64 -> 1024 -> 1024 -> 1024 -> 16, fp32",
                       "char_gpt": "6 layers, d 384, 6 heads, 128 tokens, random weights, fp32",
                       "call": "pinned host input -> GPU forward -> host output, synchronous",
                       "requests_per_queue_run": args.requests}
    write_json(args.out, out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("roofline")
    r.add_argument("--out", required=True)
    r.add_argument("--stream-elems", type=int, default=1 << 28)
    r.add_argument("--gemm-k", type=int, default=8192)
    r.add_argument("--gemm-m", type=int, nargs="+", default=[2 ** i for i in range(14)])
    r.add_argument("--gemm-dtypes", nargs="+", default=["fp16", "fp32"])
    r.add_argument("--reps", type=int, default=20)
    m = sub.add_parser("memory")
    m.add_argument("--out", required=True)
    m.add_argument("--width", type=int, default=4096)
    m.add_argument("--layers", type=int, default=16)
    m.add_argument("--batches", type=int, nargs="+", default=[256, 512, 1024, 2048, 4096, 8192])
    m.add_argument("--ckpt-layers", type=int, default=32)
    m.add_argument("--ckpt-batch", type=int, default=4096)
    m.add_argument("--segments", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    m.add_argument("--steps", type=int, default=3)
    q = sub.add_parser("quant")
    q.add_argument("--out", required=True)
    q.add_argument("--text", required=True)
    q.add_argument("--d", type=int, default=384)
    q.add_argument("--layers", type=int, default=6)
    q.add_argument("--heads", type=int, default=6)
    q.add_argument("--ctx", type=int, default=256)
    q.add_argument("--batch", type=int, default=128)
    q.add_argument("--steps", type=int, default=2000)
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--eval-every", type=int, default=100)
    q.add_argument("--lr", type=float, default=1e-3)
    q.add_argument("--eval-batches", type=int, default=40)
    q.add_argument("--ckpt-dir", default=None, help="where to keep the trained weights (see save_char_checkpoint)")
    s = sub.add_parser("serving")
    s.add_argument("--out", required=True)
    s.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024])
    s.add_argument("--reps", type=int, default=50)
    s.add_argument("--rhos", type=float, nargs="+", default=[0.2, 0.4, 0.6, 0.8, 0.9])
    s.add_argument("--batch-loads", type=float, nargs="+", default=[0.5, 1.0, 2.0, 4.0, 8.0])
    s.add_argument("--requests", type=int, default=3000)
    args = p.parse_args()
    {"roofline": measure_roofline, "memory": measure_memory, "quant": measure_quant, "serving": measure_serving}[args.cmd](args)


if __name__ == "__main__":
    main()
