"""Frames-per-second budget of pixel PPO on the X2 course: renderer, policy and learner, measured on one GPU.

  learner   measure the CNN encoders of pixel RL: policy inference (frames/s) and PPO update (samples/s)
            Nature CNN (Mnih et al. 2015) and IMPALA CNN (Espeholt et al. 2018, arXiv 1802.01561), bf16
  table     combine the learner numbers with the renderer numbers (bench_composite.py, mujofil course bench)
            into the wall time of a PPO run: T = S / fps_collect + S * epochs / fps_update

fps_collect = 1 / (1 / fps_render + 1 / fps_policy) for one GPU that both renders and acts, at N worlds.
An estimate, not a PPO run: it leaves out the physics substeps of a control step, the reward and the loss on
other heads; the measured parts come with their files.

Usage (repository root, mujofil venv):
  python -m integrations.drone_mujoco.splat.rl_budget learner --out results/rl_learner_TAG.json
  python -m integrations.drone_mujoco.splat.rl_budget table --learner results/rl_learner_TAG.json \
      --composite results/composite_fps_TAG.json --mujofil ../../mujofil/results/course_fps_TAG.json \
      --out results/vision_rl_budget_TAG.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn


class NatureCNN(nn.Module):
    def __init__(self, res: int, n_out: int = 4):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(3, 32, 8, 4), nn.ReLU(), nn.Conv2d(32, 64, 4, 2), nn.ReLU(),
                                  nn.Conv2d(64, 64, 3, 1), nn.ReLU(), nn.Flatten())
        n = self.conv(torch.zeros(1, 3, res, res)).shape[1]
        self.head = nn.Sequential(nn.Linear(n, 512), nn.ReLU(), nn.Linear(512, 2 * n_out + 1))

    def forward(self, x):
        return self.head(self.conv(x))


class _Res(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.a, self.b = nn.Conv2d(c, c, 3, padding=1), nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        return x + self.b(torch.relu(self.a(torch.relu(x))))


class ImpalaCNN(nn.Module):
    def __init__(self, res: int, n_out: int = 4, chans=(16, 32, 32)):
        super().__init__()
        layers, c_in = [], 3
        for c in chans:
            layers += [nn.Conv2d(c_in, c, 3, padding=1), nn.MaxPool2d(3, 2, padding=1), _Res(c), _Res(c)]
            c_in = c
        self.conv = nn.Sequential(*layers, nn.ReLU(), nn.Flatten())
        n = self.conv(torch.zeros(1, 3, res, res)).shape[1]
        self.head = nn.Sequential(nn.Linear(n, 256), nn.ReLU(), nn.Linear(256, 2 * n_out + 1))

    def forward(self, x):
        return self.head(self.conv(x))


INT32_MAX = 2**31 - 1


def largest_activation(net_cls, res: int) -> int:
    """Elements of the largest tensor of one sample in the forward pass (input included)."""
    net, sizes = net_cls(res), [3 * res * res]
    hooks = [m.register_forward_hook(lambda m, i, o: sizes.append(o[0].numel())) for m in net.modules()
             if not list(m.children())]
    with torch.no_grad():
        net(torch.zeros(1, 3, res, res))
    for h in hooks:
        h.remove()
    return max(sizes)


def measure(net_cls, res: int, n_act: int, minibatch: int, reps: int = 20) -> dict:
    dev = torch.device("cuda")
    net = net_cls(res).to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.Adam(net.parameters(), lr=3e-4)
    obs = torch.randint(0, 255, (n_act, res, res, 3), dtype=torch.uint8, device=dev)

    # Above 2**31 elements in one tensor some CUDA kernels index out of bounds: impala_cnn at 128 px, minibatch
    # 16384 (4.3e9 elements after the first conv) stopped the sweep with "an illegal memory access" on an H200
    # (job 26188122). So a batch runs in pieces of at most `piece` samples; the update accumulates the gradients.
    piece = max(1, INT32_MAX // largest_activation(net_cls, res))

    def x_of(o):
        return o.permute(0, 3, 1, 2).float().div(255).contiguous(memory_format=torch.channels_last)

    def act():
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            return torch.cat([net(x_of(o)) for o in obs.split(piece)])

    mb = obs[:minibatch] if minibatch <= n_act else obs.repeat(minibatch // n_act + 1, 1, 1, 1)[:minibatch]

    def update():
        opt.zero_grad(set_to_none=True)
        for o in mb.split(piece):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = net(x_of(o)).float().pow(2).mean() * (len(o) / len(mb))
            loss.backward()
        opt.step()

    out = {}
    torch.cuda.reset_peak_memory_stats()
    for name, fn, n in (("policy_fps", act, n_act), ("update_samples_per_s", update, minibatch)):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        torch.cuda.synchronize()
        out[name] = n * reps / (time.perf_counter() - t0)
    out["params"] = sum(p.numel() for p in net.parameters())
    out["pieces_policy"], out["pieces_update"] = -(-n_act // piece), -(-minibatch // piece)
    out["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
    del net, opt, obs, mb
    torch.cuda.empty_cache()
    return out


def learner(out: Path) -> None:
    torch.backends.cudnn.benchmark = True
    rows = []

    def write():
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                                   "gpu_mem_total_gb": torch.cuda.get_device_properties(0).total_memory / 1e9,
                                   "rows": rows}, indent=1))

    for res in (128, 256):
        for name, cls in (("nature_cnn", NatureCNN), ("impala_cnn", ImpalaCNN)):
            # Minibatch sweep: update throughput against memory (the owner's rule: fill 60-80 % of the GPU memory
            # while the throughput still rises). The budget table uses minibatch 1024 unless a larger one is faster.
            for n_act, mbs in ((256, (1024,)), (1024, (1024, 4096)), (4096, (1024, 4096, 16384))):
                for mbatch in mbs:
                    try:
                        r = measure(cls, res, n_act, minibatch=mbatch)
                    except torch.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        rows.append({"encoder": name, "res": res, "n_worlds": n_act, "minibatch": mbatch,
                                     "error": "out of memory"})
                        continue
                    rows.append({"encoder": name, "res": res, "n_worlds": n_act, "minibatch": mbatch, **r})
                    print(f"{name:10s} {res}px N={n_act:5d} mb={mbatch:6d} policy {r['policy_fps']:10.0f} frames/s  "
                          f"update {r['update_samples_per_s']:9.0f} samples/s  peak {r['peak_mem_gb']:6.1f} GB",
                          flush=True)
                    write()  # after each row: a crash keeps the rows measured so far

    write()


def best_render(rows: list, key: str, res: int, n: int, field: str = "fps"):
    c = [r for r in rows if r.get(key[0]) == key[1] and r.get("res") == res and r.get("n") == n and field in r]
    return c[0][field] if c else None


def table(learner_json: Path, composite, mujofil: Path | None, out: Path, steps=(1e7, 1e8), epochs=4) -> None:
    """composite: one composite_fps JSON or a list of them (one for each splat scene)."""
    L = json.loads(learner_json.read_text())
    composite = [composite] if isinstance(composite, Path) else list(composite)
    Cs = [json.loads(c.read_text()) for c in composite]
    M = json.loads(mujofil.read_text()) if mujofil and mujofil.exists() else {"rows": []}
    renderers = [("plain MuJoCo (raycaster)", ("mode", "plain"), Cs[0]["rows"])]
    for C in Cs:
        ng = next((r["n_gaussians"] for r in C["rows"] if "n_gaussians" in r and r.get("mode") != "plain"), None)
        tag = f", {ng / 1e6:.1f} M Gaussians" if ng else ""
        renderers += [(f"gsplat background only{tag}", ("mode", "splat"), C["rows"]),
                      (f"hybrid: raycaster gates + gsplat{tag}", ("mode", "hybrid"), C["rows"]),
                      (f"hybrid: mujofil PBR gates + gsplat{tag}", ("mode", "hybrid_pbr"), C["rows"])]
    renderers += [("mujofil PBR (train preset)", ("renderer", "mujofil_train"), M["rows"]),
                  ("MuJoCo Warp raycaster (course bench)", ("renderer", "mjwarp"), M["rows"]),
                  ("mujoco.Renderer (CPU loop)", ("renderer", "mujoco"), M["rows"])]
    rows = []
    for res in (128, 256):
        for n in (256, 1024):
            ok = [r for r in L["rows"] if r["encoder"] == "impala_cnn" and r["res"] == res and "policy_fps" in r]
            pol = [r for r in ok if r["n_worlds"] == n] or ok
            if not pol:
                continue
            p = dict(pol[0])
            # Update rate: the fastest minibatch measured for this encoder and resolution.
            p["update_samples_per_s"] = max(r["update_samples_per_s"] for r in ok)
            for label, key, src in renderers:
                f = best_render(src, key, res, n)
                if f is None:
                    continue
                collect = 1.0 / (1.0 / f + 1.0 / p["policy_fps"])
                row = {"renderer": label, "res": res, "n_worlds": n, "render_fps": f, "policy_fps": p["policy_fps"],
                       "update_samples_per_s": p["update_samples_per_s"], "collect_fps": collect}
                for s in steps:
                    row[f"hours_{s:.0e}"] = (s / collect + s * epochs / p["update_samples_per_s"]) / 3600.0
                rows.append(row)
    payload = {"what": "estimated wall time of pixel PPO, IMPALA CNN encoder, one GPU renders and learns",
               "formula": "T = S / collect_fps + S * epochs / update_samples_per_s; "
                          "collect_fps = 1 / (1 / render_fps + 1 / policy_fps)",
               "epochs": epochs, "learner": str(learner_json.name), "composite": [c.name for c in composite],
               "mujofil": str(mujofil.name) if mujofil else None, "gpu": L["gpu"], "rows": rows}
    out.write_text(json.dumps(payload, indent=1))
    for r in rows:
        hours = "  ".join(f"{s:.0e} steps: {r[f'hours_{s:.0e}']:7.2f} h" for s in steps)
        print(f"{r['renderer']:36s} {r['res']:4d}px N={r['n_worlds']:5d} render {r['render_fps']:9.0f}  "
              f"collect {r['collect_fps']:9.0f}  {hours}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["learner", "table"])
    ap.add_argument("--learner", type=Path)
    ap.add_argument("--composite", type=Path, nargs="+")
    ap.add_argument("--mujofil", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.cmd == "learner":
        learner(a.out)
    else:
        table(a.learner, a.composite, a.mujofil, a.out)


if __name__ == "__main__":
    main()
