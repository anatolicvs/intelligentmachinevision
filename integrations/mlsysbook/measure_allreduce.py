"""AllReduce and data-parallel step time on all GPUs of one node (NCCL).

    python -m integrations.mlsysbook.measure_allreduce --out integrations/mlsysbook/results/allreduce.json

Part 1: time of one AllReduce of S bytes for S = 1 KiB ... 1 GiB, with the default NCCL algorithm and with
NCCL_ALGO=Ring. A least-squares fit of t(S) = a + c S over S >= 1 MiB gives, for the ring, the startup
alpha = a / (2 (N-1)) and the bandwidth B = 2 (N-1) / (N c) of the ring model (vol2 ch 5, section "Ring AllReduce").
Part 2: weak scaling of data parallelism with an MLP on 1, 2, 4, ... GPUs, each GPU with the same batch:
gradient AllReduce after the backward pass (no overlap) and DistributedDataParallel (overlap with backward).
"""

import argparse
import os
import socket
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

from . import models
from .common import run_meta, tensorboard_writer, write_json


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def init(rank, world, port, algo):
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    if algo:
        os.environ["NCCL_ALGO"] = algo
    else:
        os.environ.pop("NCCL_ALGO", None)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world, device_id=torch.device(f"cuda:{rank}"))


def sweep_worker(rank, world, port, algo, sizes, queue):
    init(rank, world, port, algo)
    rows = []
    for size in sizes:
        x = torch.ones(size // 4, device="cuda")
        iters = 50 if size <= 1 << 24 else 10
        for _ in range(5):
            dist.all_reduce(x)
        torch.cuda.synchronize()
        dist.barrier()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        times = []
        for _ in range(5):
            start.record()
            for _ in range(iters):
                dist.all_reduce(x)
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end) / iters)
        t = torch.tensor([float(np.median(times))], device="cuda")
        dist.all_reduce(t, op=dist.ReduceOp.MAX)  # the slowest rank sets the time
        rows.append({"bytes": size, "ms": t.item()})
        del x
    if rank == 0:
        queue.put(rows)
    dist.destroy_process_group()


def mlp(width, layers):
    mods = []
    for _ in range(layers):
        mods += [nn.Linear(width, width), nn.ReLU()]
    return nn.Sequential(*mods)


def ddp_worker(rank, world, port, cfg, queue):
    init(rank, world, port, None)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(0)
    model = mlp(cfg["width"], cfg["layers"]).cuda()
    params = sum(p.numel() for p in model.parameters())
    x = torch.randn(cfg["batch"], cfg["width"], device="cuda")
    result = {"world": world, "params": params}
    writer = tensorboard_writer("mlsysbook", f"ddp_{cfg['job']}_world{world}") if rank == 0 else None
    for mode in ("no_overlap", "overlap"):
        if mode == "overlap" and world > 1:
            net = nn.parallel.DistributedDataParallel(model, device_ids=[rank])
        else:
            net = model
        opt = torch.optim.SGD(net.parameters(), lr=1e-6)
        times = []
        for step in range(cfg["steps"] + 3):
            torch.cuda.synchronize()
            dist.barrier()
            t0 = time.perf_counter()
            loss = net(x).pow(2).mean()
            loss.backward()
            if mode == "no_overlap" and world > 1:
                flat = torch.cat([p.grad.view(-1) for p in model.parameters()])
                dist.all_reduce(flat)
                flat /= world
                off = 0
                for p in model.parameters():
                    p.grad.copy_(flat[off : off + p.numel()].view_as(p))
                    off += p.numel()
            opt.step()
            opt.zero_grad(set_to_none=False)
            torch.cuda.synchronize()
            if step >= 3:
                times.append((time.perf_counter() - t0) * 1e3)
                if writer:
                    writer.add_scalar(f"step_ms/{mode}", times[-1], step)
        t = torch.tensor([float(np.median(times))], device="cuda")
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        result[f"{mode}_step_ms"] = t.item()
        if mode == "overlap" and world > 1:
            model = net.module
    if writer:
        writer.close()
    if rank == 0:
        queue.put(result)
    dist.destroy_process_group()


def run(target, world, port, *args):
    """Start `world` processes of target(rank, world, port, *args, queue); return what rank 0 puts in the queue."""
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    procs = [ctx.Process(target=target, args=(r, world, port, *args, queue)) for r in range(world)]
    for p in procs:
        p.start()
    out = queue.get()
    for p in procs:
        p.join()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-log2", type=int, default=10)
    ap.add_argument("--max-log2", type=int, default=30)
    ap.add_argument("--width", type=int, default=4096)
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--steps", type=int, default=10)
    args = ap.parse_args()
    world = torch.cuda.device_count()
    sizes = [1 << k for k in range(args.min_log2, args.max_log2 + 1, 2)]
    out = {"meta": run_meta("allreduce", 0), "world": world, "sweeps": {}, "fits": {}}
    out["meta"]["gpus"] = [torch.cuda.get_device_name(i) for i in range(world)]
    if world >= 2:
        for algo in (None, "Ring"):
            rows = run(sweep_worker, world, free_port(), algo, sizes)
            for r in rows:
                r["bus_bandwidth_gb_s"] = models.bus_bandwidth(world, r["bytes"], r["ms"] / 1e3) / 1e9
            key = algo or "default"
            out["sweeps"][key] = rows
            big = [r for r in rows if r["bytes"] >= 1 << 20]
            a, c = models.fit_linear([r["bytes"] for r in big], [r["ms"] / 1e3 for r in big])
            small = min(rows, key=lambda r: r["bytes"])
            out["fits"][key] = {"intercept_s": a, "slope_s_per_byte": c,
                                "alpha_s": a / (2 * (world - 1)),
                                "bandwidth_gb_s": 2 * (world - 1) / (world * c) / 1e9,
                                "smallest_message_ms": small["ms"], "fit_range_bytes": [big[0]["bytes"], big[-1]["bytes"]]}
            print(f"[allreduce] {key}: alpha {out['fits'][key]['alpha_s'] * 1e6:.1f} us, "
                  f"B {out['fits'][key]['bandwidth_gb_s']:.1f} GB/s", flush=True)
    cfg = {"width": args.width, "layers": args.layers, "batch": args.batch, "steps": args.steps,
           "job": out["meta"]["job"]}
    out["ddp"] = []
    w = 1
    while w <= world:
        res = run(ddp_worker, w, free_port(), cfg)
        out["ddp"].append(res)
        print(f"[allreduce] DDP world {w}: no overlap {res['no_overlap_step_ms']:.1f} ms, "
              f"overlap {res['overlap_step_ms']:.1f} ms", flush=True)
        w *= 2
    out["ddp_settings"] = {**cfg, "dtype": "fp32, TF32 matmul", "optimizer": "SGD",
                           "gradient_bytes": out["ddp"][0]["params"] * 4}
    write_json(args.out, out)


if __name__ == "__main__":
    main()
