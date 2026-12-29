"""Offline navigation benchmark on InternData-N1 (ours).

Task A, VLN-CE R2R: predict the next discrete action (STOP, FORWARD, LEFT, RIGHT) of the expert at each frame.
Task B, VLN-N1 Replica: predict the next 8 ground positions of the camera (every 3rd frame, 2.4 s at 10 fps).
Both tasks hold out whole scenes: the test scenes never appear in training.

Usage (from the repository root, lesson environment):
  python -m integrations.internnav.bench ce --seeds 0 1 2 3 4
  python -m integrations.internnav.bench n1 --seeds 0 1 2 3 4
Results: integrations/internnav/results/{ce,n1}_benchmark.json. TensorBoard: $TENSORBOARD_ROOT/internnav/<run>.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
try:
    from . import data, policy
except ImportError:
    sys.path.insert(0, str(HERE))
    import data  # type: ignore
    import policy  # type: ignore

IMV_DATA = pathlib.Path(os.environ.get("IMV_DATA", pathlib.Path.home() / "imv_data"))
CE_SRC = IMV_DATA / "interndata_n1" / "extracted" / "vln_ce_r2r"
N1_SRC = IMV_DATA / "interndata_n1" / "extracted" / "vln_n1_replica_zed"
FEAT = IMV_DATA / "internnav" / "features"

# Fixed scene split of the 23 downloaded VLN-CE scenes (episode counts from meta/episodes.jsonl).
CE_TEST = ("jh4fc5c5qoQ", "VVfe2KiqLaN", "dhjEzFoUFzH", "Pm6F8kyY3z2", "XcA2TqTSSAj")
CE_VAL = ("D7G3Y4RVNrH", "GdvgFV5R1Z5", "HxpKQynjfin", "YmJkqBEsHnH", "gZ6f7yhEvPG")
# Fixed split of the 11 Replica scenes of vln_n1/traj_data/replica_zed.
N1_TEST = ("office_0", "frl_apartment_4", "room_0")
N1_VAL = ("apartment_1",)

INFLECTION = 3.2  # VLN-CE inflection weight (Krantz et al. 2020, section 4)
SUCCESS_M = 3.0  # VLN success radius in metres
HORIZON, STRIDE = 8, 3


def t_interval(values, conf=0.95):
    """Mean and 95 % t-interval over seeds. A non-finite value (a median distance of inf when an agent never
    stops) gives the mean inf and no interval."""
    v = np.asarray([float(x) for x in values], dtype=np.float64)
    if v.size == 0:
        return {"mean": float("nan"), "ci95": [float("nan")] * 2, "n": 0}
    if v.size < 2 or not np.all(np.isfinite(v)):
        return {"mean": float(np.mean(v)), "ci95": [float("nan")] * 2, "n": int(v.size)}
    tq = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}.get(v.size, 1.96)
    h = tq * float(np.std(v, ddof=1)) / math.sqrt(v.size)
    m = float(np.mean(v))
    return {"mean": m, "ci95": [m - h, m + h], "n": int(v.size)}


# ------------------------------------------------------------------ metrics


def macro_f1(y, p, k=4):
    f = []
    for c in range(k):
        tp = np.sum((p == c) & (y == c))
        prec = tp / max(np.sum(p == c), 1)
        rec = tp / max(np.sum(y == c), 1)
        f.append(0.0 if tp == 0 else 2 * prec * rec / (prec + rec))
    return float(np.mean(f))


def stop_success(pred_actions, poses, radius=SUCCESS_M):
    """Success proxy on the expert path: the first predicted STOP must lie within `radius` of the goal.

    The goal is the position of the last frame. No STOP before the end counts as failure.
    Returns (success, distance in metres or inf).
    """
    stops = np.flatnonzero(np.asarray(pred_actions) == 0)
    if stops.size == 0:
        return False, float("inf")
    goal = data.yaw_and_xy(poses[-1])[1]
    d = float(np.linalg.norm(data.yaw_and_xy(poses[stops[0]])[1] - goal))
    return d <= radius, d


def baseline_metrics(eps, kind):
    """Majority (always FORWARD) and repeat-previous-expert-action baselines, without learning."""
    ys, ps, succ = [], [], []
    for e in eps:
        y = e.actions
        if kind == "forward":
            p = np.ones_like(y)
        else:  # previous expert action; FORWARD at frame 0
            p = np.concatenate([[1], y[:-1]])
        ys.append(y)
        ps.append(p)
        succ.append(stop_success(p, e.poses)[0])
    y, p = np.concatenate(ys), np.concatenate(ps)
    return {"accuracy": float(np.mean(y == p)), "macro_f1": macro_f1(y, p), "success_proxy": float(np.mean(succ))}


# ------------------------------------------------------------------ task A


def load_ce(setting, scenes=None, src=CE_SRC, feat=FEAT / "ce"):
    eps = []
    for root in data.ce_scenes(src):
        if scenes is not None and root.name not in scenes:
            continue
        f = feat / f"{root.name}.{setting}.npz"
        if not f.exists():
            raise FileNotFoundError(f"{f}: run features.py first")
        z = np.load(f)
        for e in data.load_ce_scene(root, setting):
            e.rgb = z[f"rgb_{e.index}"].astype(np.float32)
            e.dep = z[f"depth_{e.index}"].astype(np.float32)
            e.text = z[f"text_{e.index}"].astype(np.float32) if f"text_{e.index}" in z else None
            eps.append(e)
    return eps


def ce_batch(eps, vocab, torch, device):
    B, T = len(eps), max(e.length for e in eps)
    rgb = torch.zeros(B, T, 512)
    dep = torch.zeros(B, T, 256)
    y = torch.full((B, T), -100, dtype=torch.long)
    prev = torch.full((B, T), 4, dtype=torch.long)
    w = torch.zeros(B, T)
    for i, e in enumerate(eps):
        n = e.length
        rgb[i, :n] = torch.from_numpy(e.rgb[:n])
        dep[i, :n] = torch.from_numpy(e.dep[:n])
        a = torch.from_numpy(e.actions)
        y[i, :n] = a
        prev[i, 1:n] = a[:-1]
        infl = torch.ones(n)
        infl[1:][a[1:] != a[:-1]] = INFLECTION
        w[i, :n] = infl
    ids = text_batch(eps, vocab, torch)
    return [t.to(device) for t in (ids, rgb, dep, prev, y, w)]


def text_batch(eps, vocab, torch):
    """Word ids (B, L), or the frozen CLIP token states (B, L, 512) zero-padded, if the features carry them."""
    if getattr(eps[0], "text", None) is None:
        return vocab.batch([e.instruction for e in eps])
    L = max(e.text.shape[0] for e in eps)
    out = torch.zeros(len(eps), L, eps[0].text.shape[1])
    for i, e in enumerate(eps):
        out[i, : e.text.shape[0]] = torch.from_numpy(e.text)
    return out


def ce_predict(model, eps, vocab, torch, device, autoregressive):
    """Predicted actions for each episode. Teacher forcing feeds the expert's previous action;
    autoregressive feeds the model's own previous prediction (frames still come from the expert path)."""
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(eps), 64):
            chunk = eps[i : i + 64]
            ids, rgb, dep, prev, y, _ = ce_batch(chunk, vocab, torch, device)
            if not autoregressive:
                pred = model(ids, rgb, dep, prev).argmax(-1).cpu().numpy()
            else:
                T = rgb.shape[1]
                p = torch.full_like(prev, 4)
                pred = np.zeros(prev.shape, dtype=np.int64)
                for t in range(T):  # the GRU sees the prefix; recompute it each step (short episodes)
                    logits = model(ids, rgb[:, : t + 1], dep[:, : t + 1], p[:, : t + 1])[:, -1]
                    a = logits.argmax(-1)
                    pred[:, t] = a.cpu().numpy()
                    if t + 1 < T:
                        p[:, t + 1] = a
            out += [pred[j, : e.length] for j, e in enumerate(chunk)]
    return out


def ce_scores(eps, preds_tf, preds_ar):
    y = np.concatenate([e.actions for e in eps])
    p = np.concatenate(preds_tf)
    succ = [stop_success(pa, e.poses) for pa, e in zip(preds_ar, eps)]
    rec = {}
    for c, name in enumerate(data.ACTIONS):
        rec[f"recall_{name}"] = float(np.mean(p[y == c] == c)) if np.any(y == c) else float("nan")
    return {
        "accuracy": float(np.mean(y == p)),
        "macro_f1": macro_f1(y, p),
        **rec,
        "success_proxy": float(np.mean([s for s, _ in succ])),
        "stop_dist_median_m": float(np.median([d for _, d in succ])),
    }


def train_ce(variant, seed, train, val, vocab, args, torch, writer=None):
    device = args.device
    torch.manual_seed(seed)
    np.random.seed(seed)
    kw = {"full": {}, "no_text": {"use_text": False}, "no_vision": {"use_vision": False}, "no_depth": {"use_depth": False},
          "clip_full": {}, "clip_no_text": {"use_text": False}}[variant]
    if getattr(train[0], "text", None) is not None:
        kw["text_feat_dim"] = train[0].text.shape[1]
    model = policy.ActionPolicy(len(vocab), **kw).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    best, best_state, step = -1.0, None, 0
    for epoch in range(args.epochs):
        model.train()
        order = rng.permutation(len(train))
        for i in range(0, len(order), args.batch):
            ids, rgb, dep, prev, y, w = ce_batch([train[j] for j in order[i : i + args.batch]], vocab, torch, device)
            rgb = rgb + args.feat_noise * torch.randn_like(rgb)
            logits = model(ids, rgb, dep, prev)
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 4), y.reshape(-1), reduction="none")
            mask = (y.reshape(-1) >= 0).float()
            loss = (loss * w.reshape(-1) * mask).sum() / (w.reshape(-1) * mask).sum()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if writer is not None and step % 20 == 0:
                writer.add_scalar(f"{variant}/seed{seed}/train_loss", float(loss), step)
        f1 = ce_scores(val, ce_predict(model, val, vocab, torch, device, False), [np.ones(e.length, int) for e in val])["macro_f1"]
        if writer is not None:
            writer.add_scalar(f"{variant}/seed{seed}/val_macro_f1", f1, epoch)
        if f1 > best:
            best, best_state = f1, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, best


def run_ce(args, torch):
    t0 = time.time()
    all_scenes = [p.name for p in data.ce_scenes(args.ce_src)]
    train_scenes = [s for s in all_scenes if s not in CE_TEST + CE_VAL]
    # Variants named clip_* read the CLIP features (image and instruction); the others read ResNet-18 features.
    clip = all(v.startswith("clip") for v in args.variants)
    if not clip and any(v.startswith("clip") for v in args.variants):
        raise SystemExit("run the clip_* variants in their own process")
    fdir = args.feat / ("ce_clip" if clip else "ce")
    train = load_ce("125cm_0deg", train_scenes, args.ce_src, fdir)
    val = load_ce("125cm_0deg", CE_VAL, args.ce_src, fdir)
    test = load_ce("125cm_0deg", CE_TEST, args.ce_src, fdir)
    shift = load_ce("60cm_30deg", CE_TEST, args.ce_src, fdir)
    vocab = policy.Vocab([e.instruction for e in train])
    writer = _writer(args, "ce")
    res = {
        "task": "VLN-CE R2R next-action prediction, held-out scenes",
        "data": {"train_scenes": train_scenes, "val_scenes": list(CE_VAL), "test_scenes": list(CE_TEST),
                 "episodes": {"train": len(train), "val": len(val), "test": len(test)},
                 "frames": {"train": int(sum(e.length for e in train)), "test": int(sum(e.length for e in test))},
                 "vocab": len(vocab), "camera_train": "125cm_0deg", "camera_shift": "60cm_30deg",
                 "label_counts_test": np.bincount(np.concatenate([e.actions for e in test]), minlength=4).tolist()},
        "config": _config(args),
        "baselines": {"always_forward": baseline_metrics(test, "forward"), "repeat_previous": baseline_metrics(test, "previous")},
        "runs": {},
    }
    for variant in args.variants:
        for seed in args.seeds:
            model, best = train_ce(variant, seed, train, val, vocab, args, torch, writer)
            row = {"val_macro_f1": best,
                   "test": ce_scores(test, ce_predict(model, test, vocab, torch, args.device, False),
                                     ce_predict(model, test, vocab, torch, args.device, True))}
            if variant in ("full", "clip_full"):
                row["test_camera_shift"] = ce_scores(shift, ce_predict(model, shift, vocab, torch, args.device, False),
                                                     ce_predict(model, shift, vocab, torch, args.device, True))
                if seed == args.seeds[0] and args.save:
                    _save(model, vocab, args, f"ce_{variant}_seed{seed}.pt", torch)
            res["runs"].setdefault(variant, []).append({"seed": seed, **row})
            print(f"[ce] {variant} seed {seed}: acc {row['test']['accuracy']:.3f} f1 {row['test']['macro_f1']:.3f} "
                  f"succ {row['test']['success_proxy']:.3f}", flush=True)
    res["summary"] = _summary(res["runs"])
    res["seconds"] = round(time.time() - t0, 1)
    return res


# ------------------------------------------------------------------ task B


def load_n1(scenes, src=N1_SRC, feat=FEAT / "n1"):
    eps = []
    for root in sorted(p for p in pathlib.Path(src).iterdir() if (p / "meta").is_dir()):
        if root.name not in scenes:
            continue
        z = np.load(feat / f"{root.name}.npz")
        for e in data.load_n1_scene(root):
            if f"rgb_{e.index}" not in z:
                continue
            e.rgb = z[f"rgb_{e.index}"].astype(np.float32)
            e.dep = z[f"depth_{e.index}"].astype(np.float32)
            e.text = z[f"text_{e.index}"].astype(np.float32) if f"text_{e.index}" in z else None
            n = min(len(e.rgb), e.length)
            e.poses, e.rgb, e.dep = e.poses[:n], e.rgb[:n], e.dep[:n]
            eps.append(e)
    return eps


def past_motion(poses, t):
    """The last two ground steps (t-2 -> t-1 and t-1 -> t) in the ground frame of frame t: 4 numbers."""
    yaw, origin = data.yaw_and_xy(poses[t], data.N1_FORWARD)
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, s], [-s, c]])
    pts = [poses[max(t - k, 0)][:2, 3].astype(np.float64) for k in (2, 1, 0)]
    local = (rot @ (np.stack(pts) - origin).T).T
    return np.concatenate([local[1] - local[0], local[2] - local[1]]).astype(np.float32)


def n1_samples(eps):
    S = {"ids": [], "rgb": [], "dep": [], "past": [], "y": []}
    for e in eps:
        for t in range(e.length):
            S["ids"].append(e.instruction if getattr(e, "text", None) is None else e.text)
            S["rgb"].append(e.rgb[t])
            S["dep"].append(e.dep[t])
            S["past"].append(past_motion(e.poses, t))
            S["y"].append(data.future_waypoints(e.poses, t, HORIZON, STRIDE))
    return {k: (v if k == "ids" else np.stack(v)) for k, v in S.items()}


def ade_fde(pred, y):
    d = np.linalg.norm(pred - y, axis=-1)
    return float(d.mean()), float(d[:, -1].mean())


def n1_baselines(S):
    still = np.zeros_like(S["y"])
    step = S["past"][:, 2:4]  # last step, in the current ground frame
    const = step[:, None, :] * (STRIDE * np.arange(1, HORIZON + 1))[None, :, None]
    out = {}
    for name, p in (("stand_still", still), ("constant_velocity", const)):
        a, f = ade_fde(p, S["y"])
        out[name] = {"ade_m": a, "fde_m": f}
    return out


def run_n1(args, torch):
    t0 = time.time()
    scenes = [p.name for p in sorted(pathlib.Path(args.n1_src).iterdir()) if (p / "meta").is_dir()]
    tr_s = [s for s in scenes if s not in N1_TEST + N1_VAL]
    clip = all(v.startswith("clip") for v in args.variants_n1)
    if not clip and any(v.startswith("clip") for v in args.variants_n1):
        raise SystemExit("run the clip_* variants in their own process")
    fdir = args.feat / ("n1_clip" if clip else "n1")
    train, val, test = (n1_samples(load_n1(s, args.n1_src, fdir)) for s in (tr_s, N1_VAL, N1_TEST))
    vocab = policy.Vocab([] if clip else train["ids"], min_count=1)
    writer = _writer(args, "n1")
    res = {"task": "VLN-N1 Replica waypoint prediction (8 points, 2.4 s), held-out scenes",
           "data": {"train_scenes": tr_s, "val_scenes": list(N1_VAL), "test_scenes": list(N1_TEST),
                    "samples": {"train": len(train["y"]), "val": len(val["y"]), "test": len(test["y"])}, "vocab": len(vocab)},
           "config": _config(args),
           "baselines": n1_baselines(test), "runs": {}}
    dev = args.device

    def text(S, idx):
        if not clip:
            return vocab.batch([S["ids"][i] for i in idx])
        L = max(S["ids"][i].shape[0] for i in idx)
        out = torch.zeros(len(idx), L, 512)
        for k, i in enumerate(idx):
            out[k, : S["ids"][i].shape[0]] = torch.from_numpy(S["ids"][i])
        return out

    def tensors(S, idx):
        return (text(S, idx).to(dev), torch.from_numpy(S["rgb"][idx]).to(dev),
                torch.from_numpy(S["dep"][idx]).to(dev), torch.from_numpy(S["past"][idx]).to(dev),
                torch.from_numpy(S["y"][idx]).to(dev))

    def evaluate(model, S):
        model.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(S["y"]), 1024):
                idx = np.arange(i, min(i + 1024, len(S["y"])))
                ids, rgb, dep, past, _ = tensors(S, idx)
                preds.append(model(ids, rgb, dep, past).cpu().numpy())
        a, f = ade_fde(np.concatenate(preds), S["y"])
        return {"ade_m": a, "fde_m": f}

    for variant in args.variants_n1:
        kw = {"full": {}, "no_text": {"use_text": False}, "no_vision": {"use_vision": False},
              "clip_full": {"text_feat_dim": 512}, "clip_no_text": {"use_text": False, "text_feat_dim": 512}}[variant]
        for seed in args.seeds:
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            model = policy.WaypointPolicy(len(vocab), horizon=HORIZON, **kw).to(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
            best, best_state, step = float("inf"), None, 0
            for epoch in range(args.epochs):
                model.train()
                order = rng.permutation(len(train["y"]))
                for i in range(0, len(order), 256):
                    ids, rgb, dep, past, y = tensors(train, order[i : i + 256])
                    loss = (model(ids, rgb + args.feat_noise * torch.randn_like(rgb), dep, past) - y).norm(dim=-1).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    step += 1
                    if writer is not None and step % 50 == 0:
                        writer.add_scalar(f"n1/{variant}/seed{seed}/train_ade", float(loss), step)
                v = evaluate(model, val)["ade_m"]
                if writer is not None:
                    writer.add_scalar(f"n1/{variant}/seed{seed}/val_ade", v, epoch)
                if v < best:
                    best, best_state = v, {k: t.detach().clone() for k, t in model.state_dict().items()}
            model.load_state_dict(best_state)
            row = {"seed": seed, "val_ade_m": best, "test": evaluate(model, test)}
            res["runs"].setdefault(variant, []).append(row)
            print(f"[n1] {variant} seed {seed}: ADE {row['test']['ade_m']:.3f} FDE {row['test']['fde_m']:.3f}", flush=True)
            if variant in ("full", "clip_full") and seed == args.seeds[0] and args.save:
                _save(model, vocab, args, f"n1_{variant}_seed{seed}.pt", torch)
    res["summary"] = _summary(res["runs"])
    res["seconds"] = round(time.time() - t0, 1)
    return res


# ------------------------------------------------------------------ shared


def _config(args):
    """The arguments, with the data folder written as $IMV_DATA so the results file holds no local path."""
    out = {}
    for k, v in vars(args).items():
        v = str(v) if isinstance(v, pathlib.Path) else v
        out[k] = v.replace(str(IMV_DATA), "$IMV_DATA") if isinstance(v, str) else v
    return out


def _summary(runs):
    out = {}
    for variant, rows in runs.items():
        out[variant] = {}
        for part in ("test", "test_camera_shift"):
            if part not in rows[0]:
                continue
            out[variant][part] = {m: t_interval([r[part][m] for r in rows]) for m in rows[0][part]}
    return out


def _writer(args, task):
    root = os.environ.get("TENSORBOARD_ROOT")
    if not root or args.no_tensorboard:
        return None
    from torch.utils.tensorboard import SummaryWriter

    return SummaryWriter(str(pathlib.Path(root) / "internnav" / f"{task}_{args.run_name}"))


def _save(model, vocab, args, name, torch):
    out = IMV_DATA / "internnav" / "checkpoints" / args.run_name
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "vocab": vocab.words}, out / name)


def _finite(x):
    """Strict JSON has no Infinity or NaN: write such values as null."""
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_finite(v) for v in x]
    return None if isinstance(x, float) and not math.isfinite(x) else x


def merge(paths, out):
    """Join result files of parallel processes (same task, other variants or seeds) into one file."""
    parts = [json.loads(pathlib.Path(p).read_text()) for p in paths]
    res = dict(parts[0])
    res["runs"] = {}
    for part in parts:
        for variant, rows in part["runs"].items():
            res["runs"].setdefault(variant, []).extend(rows)
    for rows in res["runs"].values():
        rows.sort(key=lambda r: r["seed"])
    res["summary"] = _summary(res["runs"])
    res["seconds"] = max(p["seconds"] for p in parts)
    res["processes"] = len(parts)
    if "data" in res:  # the clip_* parts carry no word list: keep the size of the real one
        res["data"]["vocab"] = max(p["data"]["vocab"] for p in parts)
    for k in ("run_name", "out", "variants_n1"):  # they differ from part to part
        res["config"].pop(k, None)
    res["config"]["seeds"] = sorted({r["seed"] for rows in res["runs"].values() for r in rows})
    res["config"]["variants"] = sorted(res["runs"])
    res["job"] = os.environ.get("BENCH_JOB") or os.environ.get("SLURM_JOB_ID")
    out = pathlib.Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(_finite(res), indent=1, allow_nan=False) + "\n")
    print(f"[bench] merged {len(parts)} files into {out}")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "merge":
        return merge(argv[2:], argv[1])
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("task", choices=["ce", "n1"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--variants", nargs="+", default=["full", "no_text", "no_vision", "no_depth"])
    ap.add_argument("--variants-n1", nargs="+", default=["full", "no_text", "no_vision"])
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--feat-noise", type=float, default=0.1)
    ap.add_argument("--device", default=None)
    ap.add_argument("--ce-src", type=pathlib.Path, default=CE_SRC)
    ap.add_argument("--n1-src", type=pathlib.Path, default=N1_SRC)
    ap.add_argument("--feat", type=pathlib.Path, default=FEAT)
    ap.add_argument("--out", type=pathlib.Path, default=None)
    ap.add_argument("--run-name", default=time.strftime("%Y%m%d_%H%M%S"))
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--no-tensorboard", action="store_true")
    args = ap.parse_args(argv)
    import torch

    args.device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    res = run_ce(args, torch) if args.task == "ce" else run_n1(args, torch)
    res["device"] = torch.cuda.get_device_name(0) if args.device.startswith("cuda") else "cpu"
    out = args.out or (HERE / "results" / f"{args.task}_benchmark.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(f"[bench] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
