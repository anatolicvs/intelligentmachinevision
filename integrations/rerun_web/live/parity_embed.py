"""Embedding parity (ours): vLLM mean-pooled Nemotron vectors against the lesson's transformers vectors.

Three steps, three environments (the job live_job.sh runs them):

  hf       lesson environment ($NVLA/venv), one GPU: encoders.nemotron_embedding (transformers, bfloat16) for every
           instruction, the token ids, the time per instruction, and the last hidden state at every position for
           the pair "... on the left" / "... on the right".
             python -m integrations.rerun_web.live.parity_embed hf --texts TEXTS.json --out hf.npz
  vllm     backend environment, the vLLM server must run: one request per instruction, one request with all of
           them (batch), and the token ids of /tokenize.
             python -m integrations.rerun_web.live.parity_embed vllm --texts TEXTS.json --out vllm.npz
  compare  backend environment: vLLM against the fresh transformers run and against the vectors stored in the
           Hub checkpoints (raw = text_emb + text_center for a centered checkpoint).
             python -m integrations.rerun_web.live.parity_embed compare --hf hf.npz --vllm vllm.npz \
                 --checkpoints DIR --out parity_embed.json
  texts    write TEXTS.json: every instruction of the four Hub checkpoints (config.json "texts"), in order.
             python -m integrations.rerun_web.live.parity_embed texts --checkpoints DIR --out TEXTS.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

CHECKPOINTS = ("metaworld", "so101_state", "so101_state_centered", "so101_vision")
PAIR = ("lift the cube and hold it on the left", "lift the cube and hold it on the right")


def checkpoint_texts(root: pathlib.Path) -> list[str]:
    texts = []
    for name in CHECKPOINTS:
        for t in json.loads((root / name / "config.json").read_text())["texts"]:
            if t not in texts:
                texts.append(t)
    return texts


def stored_vectors(root: pathlib.Path) -> dict[str, dict[str, np.ndarray]]:
    """checkpoint -> text -> the raw Nemotron vector that the checkpoint holds (centering undone)."""
    from safetensors.numpy import load_file
    out = {}
    for name in CHECKPOINTS:
        cfg = json.loads((root / name / "config.json").read_text())
        arrays = load_file(str(root / name / "model.safetensors"))
        emb = arrays["text_emb"].astype(np.float64)
        if "text_center" in arrays:
            emb = emb + arrays["text_center"].astype(np.float64)[None]
        out[name] = {t: emb[i] for i, t in enumerate(cfg["texts"])}
    return out


def compare_vectors(a: np.ndarray, b: np.ndarray) -> dict:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return {"cosine": float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))),
            "max_abs_diff": float(np.abs(a - b).max()),
            "rel_l2": float(np.linalg.norm(a - b) / np.linalg.norm(b))}


def cmd_texts(args) -> int:
    texts = checkpoint_texts(args.checkpoints)
    args.out.write_text(json.dumps(texts, indent=1) + "\n")
    print(f"[parity_embed] {len(texts)} instructions -> {args.out}")
    return 0


def cmd_hf(args) -> int:
    import torch

    from vla.nemotron_vla import encoders, fetch
    fetch.verify()
    texts = json.loads(args.texts.read_text())
    t0 = time.time()
    model, tok = encoders.load_nemotron("cuda")
    load_s = time.time() - t0
    encoders.nemotron_embedding(model, tok, texts[0])                       # warm-up
    torch.cuda.synchronize()
    vecs, secs, ids = [], [], []
    for t in texts:
        s = time.perf_counter()
        vecs.append(encoders.nemotron_embedding(model, tok, t))
        torch.cuda.synchronize()
        secs.append(time.perf_counter() - s)
        ids.append(tok(t)["input_ids"])
    # Last hidden state (after the final norm) at every position of the left/right pair.
    hidden = []
    with torch.no_grad():
        for t in PAIR:
            enc = tok(t, return_tensors="pt")
            out = model(input_ids=enc["input_ids"].cuda(), output_hidden_states=True)
            hidden.append(out.hidden_states[-1][0].float().cpu().numpy())
    np.savez(args.out, texts=np.array(texts), vectors=np.stack(vecs).astype(np.float32),
             seconds=np.array(secs), ids=np.array(json.dumps(ids)), hidden_left=hidden[0], hidden_right=hidden[1],
             load_s=np.array(load_s), gpu=np.array(torch.cuda.get_device_name(0)),
             peak_gb=np.array(torch.cuda.max_memory_allocated() / 2**30))
    print(f"[parity_embed] hf: {len(texts)} vectors, {1000 * np.median(secs):.1f} ms median per instruction, "
          f"load {load_s:.0f} s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    return 0


def cmd_vllm(args) -> int:
    from integrations.rerun_web.live import protocol
    texts = json.loads(args.texts.read_text())
    enc = protocol.VLLMEncoder(args.url, args.model)
    enc.embed(texts[:1])                                                     # warm-up
    single, secs = [], []
    for t in texts:
        s = time.perf_counter()
        single.append(enc.embed([t])[0])
        secs.append(time.perf_counter() - s)
    s = time.perf_counter()
    batch = enc.embed(texts)
    batch_s = time.perf_counter() - s
    ids = [enc.tokenize(t) for t in texts]
    np.savez(args.out, texts=np.array(texts), single=np.stack(single), batch=batch, seconds=np.array(secs),
             batch_s=np.array(batch_s), ids=np.array(json.dumps(ids)))
    print(f"[parity_embed] vllm: {len(texts)} vectors, {1000 * np.median(secs):.1f} ms median per request, "
          f"batch of {len(texts)} in {1000 * batch_s:.1f} ms")
    return 0


def side_analysis(root: pathlib.Path, texts: list[str], hf, vl, name: str = "so101_state_centered") -> dict:
    """Where each centered vector of one checkpoint lies, for each source (stored, transformers, vLLM).

    side: projection on the axis from the stored "right" training vector to the "left" one, in units of half the
    distance between them (stored left = +1, stored right = -1). orthogonal: the rest of the vector, same unit.
    text_proj_cosine: cosine between the checkpoint's text_proj output (Linear, then LayerNorm: upstream
    models.py, text_proj) for this vector and for the stored vector. The policy sees only that output.
    """
    from safetensors.numpy import load_file
    cfg = json.loads((root / name / "config.json").read_text())
    w = {k: v.astype(np.float64) for k, v in load_file(str(root / name / "model.safetensors")).items()}
    center, emb = w["text_center"], w["text_emb"]
    order = list(cfg["texts"])
    axis = emb[order.index(PAIR[0])] - emb[order.index(PAIR[1])]
    half, unit = np.linalg.norm(axis) / 2, axis / np.linalg.norm(axis)

    def proj(c):
        h = w["model.text_proj.0.weight"] @ c + w["model.text_proj.0.bias"]
        h = (h - h.mean()) / np.sqrt(h.var() + 1e-5)                  # nn.LayerNorm, eps 1e-5
        return h * w["model.text_proj.1.weight"] + w["model.text_proj.1.bias"]

    def cos(a, b):
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

    out = {"checkpoint": name, "half_axis_norm": float(half), "text_center_norm": float(np.linalg.norm(center)),
           "sources": {}}
    sources = {"stored": None, "transformers": hf["vectors"], "vllm_single": vl["single"], "vllm_batch": vl["batch"]}
    for src, arr in sources.items():
        rows = []
        for k, t in enumerate(order):
            c = emb[k] if arr is None else arr[texts.index(t)].astype(np.float64) - center
            s = float(c @ unit)
            rows.append({"text": t, "side": round(s / half, 4),
                         "orthogonal": round(float(np.linalg.norm(c - s * unit)) / half, 4),
                         "text_proj_cosine": round(cos(proj(c), proj(emb[k])), 6)})
        out["sources"][src] = rows
    return out


def cmd_compare(args) -> int:
    hf, vl = np.load(args.hf), np.load(args.vllm)
    texts = [str(t) for t in hf["texts"]]
    assert texts == [str(t) for t in vl["texts"]], "the two runs used different instruction lists"
    hf_ids, vl_ids = json.loads(str(hf["ids"])), json.loads(str(vl["ids"]))
    stored = stored_vectors(args.checkpoints)
    rows = []
    for i, t in enumerate(texts):
        row = {"text": t, "tokens": len(hf_ids[i]), "same_token_ids": hf_ids[i] == vl_ids[i],
               "vllm_vs_hf": compare_vectors(vl["single"][i], hf["vectors"][i]),
               "vllm_batch_vs_single": compare_vectors(vl["batch"][i], vl["single"][i]),
               "stored": {}}
        for name, table in stored.items():
            if t in table:
                row["stored"][name] = {"vllm_vs_stored": compare_vectors(vl["single"][i], table[t]),
                                       "hf_vs_stored": compare_vectors(hf["vectors"][i], table[t])}
        rows.append(row)

    # Why the side word almost vanishes from a causal mean: positions before the last token see the same prefix.
    hl, hr = hf["hidden_left"], hf["hidden_right"]
    pair = {}
    if hl.shape == hr.shape:
        diff = np.abs(hl - hr).max(axis=1)
        n = hl.shape[0]
        pair = {"tokens": int(n), "max_abs_diff_per_position": [round(float(d), 6) for d in diff],
                "positions_identical": int((diff == 0).sum()),
                "mean_diff_norm": float(np.linalg.norm(hl.mean(0) - hr.mean(0))),
                "last_token_diff_norm_over_n": float(np.linalg.norm(hl[-1] - hr[-1]) / n),
                "cosine_left_right_hf_mean": compare_vectors(hl.mean(0), hr.mean(0))["cosine"]}
    li, ri = texts.index(PAIR[0]), texts.index(PAIR[1])
    pair["cosine_left_right_vllm"] = compare_vectors(vl["single"][li], vl["single"][ri])["cosine"]
    centered = stored["so101_state_centered"]
    center = None
    from safetensors.numpy import load_file
    arrays = load_file(str(args.checkpoints / "so101_state_centered" / "model.safetensors"))
    center = arrays["text_center"].astype(np.float64)
    pair["cosine_left_right_vllm_centered"] = compare_vectors(vl["single"][li] - center,
                                                              vl["single"][ri] - center)["cosine"]
    pair["cosine_left_right_stored_centered"] = compare_vectors(centered[PAIR[0]] - center,
                                                                centered[PAIR[1]] - center)["cosine"]

    side = side_analysis(args.checkpoints, texts, hf, vl)

    def worst(key, sub=None):
        vals = []
        for r in rows:
            if sub is None:
                vals.append(r[key])
            else:
                vals.extend(v[sub] for v in r["stored"].values())
        return {"min_cosine": min(v["cosine"] for v in vals), "max_abs_diff": max(v["max_abs_diff"] for v in vals),
                "max_rel_l2": max(v["rel_l2"] for v in vals), "n": len(vals)}

    summary = {"texts": len(texts), "all_token_ids_equal": all(r["same_token_ids"] for r in rows),
               "vllm_vs_hf": worst("vllm_vs_hf"), "vllm_batch_vs_single": worst("vllm_batch_vs_single"),
               "vllm_vs_stored": worst(None, "vllm_vs_stored"), "hf_vs_stored": worst(None, "hf_vs_stored"),
               "latency_ms": {"hf_median_one_at_a_time": 1000 * float(np.median(hf["seconds"])),
                              "vllm_median_one_request": 1000 * float(np.median(vl["seconds"])),
                              "vllm_one_batch_of_all": 1000 * float(vl["batch_s"])},
               "hf_gpu": str(hf["gpu"]), "hf_load_s": float(hf["load_s"]), "hf_peak_gib": float(hf["peak_gb"])}
    report = {"summary": summary, "pair": pair, "side": side, "rows": rows}
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({"summary": summary, "pair": {k: v for k, v in pair.items()
                                                   if k != "max_abs_diff_per_position"}}, indent=1))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("texts")
    p.add_argument("--checkpoints", type=pathlib.Path, required=True)
    p.add_argument("--out", type=pathlib.Path, required=True)
    p = sub.add_parser("hf")
    p.add_argument("--texts", type=pathlib.Path, required=True)
    p.add_argument("--out", type=pathlib.Path, required=True)
    p = sub.add_parser("vllm")
    p.add_argument("--texts", type=pathlib.Path, required=True)
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--url", default="http://127.0.0.1:8100")
    p.add_argument("--model", default="nemotron-nano-9b-v2-mean")
    p = sub.add_parser("compare")
    p.add_argument("--hf", type=pathlib.Path, required=True)
    p.add_argument("--vllm", type=pathlib.Path, required=True)
    p.add_argument("--checkpoints", type=pathlib.Path, required=True)
    p.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()
    return {"texts": cmd_texts, "hf": cmd_hf, "vllm": cmd_vllm, "compare": cmd_compare}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
