"""Train the trainable part of Nemotron-VLA on precomputed features (ours).

  python -m vla.nemotron_vla.train --features FILE --out DIR [--state-slices 0:12,18:24] [--normalize]
         [--text-center] [--repeat 2]

The model is the upstream class NemotronVLA (third_party/nemotron-vla, models.py) unchanged: vision and text
projections, a state encoder, cross-attention fusion and a DDPM action head. The loop follows upstream utils.py
(train_nemotron_vla): AdamW, cosine learning rate per epoch down to 1 % of lr, gradient norm clip 1.0,
shuffled batches of 128 with the last partial batch dropped. Changes for repeatable runs:
- one seed for the model, the shuffling (a CPU generator, seed + epoch) and the diffusion noise (CUDA generator);
- deterministic kernels, no TF32; the features stay on the GPU (no DataLoader workers);
- --repeat 2 trains twice from the same seed and checks that both runs give the same weights, bit for bit.
--normalize standardizes state and action with the training mean and standard deviation (SO-101 only;
upstream MetaWorld actions are already in [-1, 1] and upstream uses raw values).
--text-center subtracts the mean of the training instruction vectors from every text vector (ours). The two
SO-101 instructions have Nemotron vectors with cosine 0.9998: their shared wording dominates the mean-pooled
state. After centering, the left-right difference is what remains, and text_proj's LayerNorm scales it up.
The checkpoint stores the centered vectors and the mean, so evaluation applies the same shift.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import time

import numpy as np
import torch

from . import data, encoders, pins, upstream


def parse_slices(text: str) -> list[tuple[int, int]]:
    """"0:12,18:24" -> [(0, 12), (18, 24)]; "" -> [] (all columns)."""
    if not text:
        return []
    return [tuple(int(v) for v in part.split(":")) for part in text.split(",")]


def select(obs: np.ndarray, slices: list[tuple[int, int]]) -> np.ndarray:
    return obs if not slices else np.concatenate([obs[:, a:b] for a, b in slices], axis=1)


def center_texts(text_emb: np.ndarray, n_train: int) -> tuple[np.ndarray, np.ndarray]:
    """Subtract the mean of the first n_train rows (the training instructions) from every row."""
    mean = text_emb[:n_train].astype(np.float64).mean(axis=0)
    return (text_emb - mean).astype(np.float32), mean.astype(np.float32)


def state_digest(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def build(meta: dict, cfg: dict, state_dim: int, action_dim: int, n_cams: int):
    m = upstream.models()
    return m.NemotronVLA(radio_dim=meta["radio_dim"] * n_cams, nemotron_dim=meta["nemotron_dim"],
                         state_dim=state_dim, action_dim=action_dim, d_model=cfg["d_model"],
                         n_heads=cfg["n_heads"], diffusion_T=cfg["diffusion_T"])


def train_once(arrays: dict, meta: dict, cams: list[str], slices, normalize: bool, cfg: dict, device: str,
               log: bool = True) -> dict:
    encoders.deterministic(cfg["seed"])
    vis = data.vision_input(arrays, cams)
    state = select(arrays["obs"], slices).astype(np.float32)
    act = arrays["actions"].astype(np.float32)
    norm = {"state": data.stats(state), "action": data.stats(act)} if normalize else {"state": None, "action": None}
    state_n = data.normalize(state, norm["state"])
    act_n = data.normalize(act, norm["action"])

    model = build(meta, cfg, state.shape[1], act.shape[1], len(cams)).to(device)
    V = torch.from_numpy(vis).to(device)
    S = torch.from_numpy(state_n).to(device)
    A = torch.from_numpy(act_n).to(device)
    T = torch.from_numpy(arrays["text_emb"]).to(device)
    I = torch.from_numpy(arrays["instruction_id"].astype(np.int64)).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"], eta_min=cfg["lr"] * 0.01)
    n, bs = len(A), cfg["batch_size"]
    losses, start = [], time.time()
    for epoch in range(cfg["epochs"]):
        model.train()
        g = torch.Generator().manual_seed(cfg["seed"] * 1_000_003 + epoch)
        order = torch.randperm(n, generator=g).to(device)
        total, count = 0.0, 0
        for b in range(n // bs):
            idx = order[b * bs:(b + 1) * bs]
            loss = model.compute_loss(V[idx], T[I[idx]], S[idx], A[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg["grad_clip"])
            opt.step()
            total += float(loss.detach()) * bs
            count += bs
        sched.step()
        losses.append(total / max(1, count))
        if log and (epoch % 10 == 0 or epoch == cfg["epochs"] - 1):
            print(f"[train] epoch {epoch + 1:3d}/{cfg['epochs']} loss {losses[-1]:.4f} "
                  f"lr {sched.get_last_lr()[0]:.2e} {time.time() - start:.0f}s", flush=True)
    return {"model": model, "losses": losses, "norm": norm, "seconds": round(time.time() - start, 1),
            "digest": state_digest(model), "state_dim": int(state.shape[1]), "action_dim": int(act.shape[1])}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--features", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--name", required=True, help="a name for the checkpoint, e.g. metaworld or so101_vision")
    parser.add_argument("--cameras", default="", help="comma list; default: all cameras of the features")
    parser.add_argument("--state-slices", default="", help="columns of obs, e.g. 0:12,18:24; default: all")
    parser.add_argument("--normalize", action="store_true")
    parser.add_argument("--text-center", action="store_true",
                        help="subtract the mean of the training instruction vectors from all text vectors")
    parser.add_argument("--repeat", type=int, default=1, help="2: train twice and compare the weights")
    parser.add_argument("--epochs", type=int, default=pins.TRAIN["epochs"])
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    cfg = dict(pins.TRAIN, epochs=args.epochs)
    arrays, meta = data.load(args.features)
    cams = args.cameras.split(",") if args.cameras else meta["cameras"]
    slices = parse_slices(args.state_slices)
    text_center = None
    if args.text_center:
        centered, text_center = center_texts(arrays["text_emb"], meta["train_texts"])
        arrays = dict(arrays, text_emb=centered)
    runs = [train_once(arrays, meta, cams, slices, args.normalize, cfg, args.device, log=(r == 0))
            for r in range(args.repeat)]
    first = runs[0]
    same = all(r["digest"] == first["digest"] for r in runs)
    if args.repeat > 1:
        print(f"[train] {args.repeat} runs from seed {cfg['seed']}: weights identical = {same} "
              f"({', '.join(r['digest'][:12] for r in runs)})")

    args.out.mkdir(parents=True, exist_ok=True)
    ckpt = args.out / f"{args.name}.pt"
    model = first["model"]
    payload = {
        "name": args.name, "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "config": model.config, "train": cfg, "cameras": cams, "state_slices": slices, "norm": first["norm"],
        "texts": meta["texts"], "text_emb": arrays["text_emb"], "text_center": text_center, "losses": first["losses"],
        "features_digest": meta["digest"], "upstream_commit": pins.UPSTREAM_COMMIT,
        "upstream_models_sha256": upstream.models().SOURCE_SHA256, "weights_digest": first["digest"],
    }
    torch.save(payload, ckpt)
    report = {
        "name": args.name, "checkpoint": str(ckpt), "weights_digest": first["digest"],
        "repeat": args.repeat, "repeat_identical": same, "repeat_digests": [r["digest"] for r in runs],
        "seconds": [r["seconds"] for r in runs], "final_loss": first["losses"][-1], "losses": first["losses"],
        "samples": int(len(arrays["actions"])), "state_dim": first["state_dim"], "action_dim": first["action_dim"],
        "cameras": cams, "state_slices": slices, "normalize": args.normalize, "text_center": args.text_center,
        "train": cfg,
        "trainable_parameters": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__,
    }
    (args.out / f"{args.name}_train.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"[train] {args.name}: final loss {report['final_loss']:.4f}, {report['trainable_parameters']} parameters, "
          f"weights {first['digest'][:16]} -> {ckpt}")
    return 0 if same else 3


if __name__ == "__main__":
    sys.exit(main())
