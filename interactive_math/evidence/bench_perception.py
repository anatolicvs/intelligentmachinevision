"""Speed of perception kernels on one GPU type (ours).

The same code, the same seed and the same PyTorch build run on each GPU type. The kernels come from the
perception chapters of the book:

  memory_copy     copy 1 GiB inside the GPU memory (1 GiB read, 1 GiB written): the yardstick for the kernels below
  pixel_to_ray    pixels of 64 cameras to unit rays in the world frame, rotation written as three products
  pixel_to_ray_matmul  the same rays, rotation as one batched matrix product of the BLAS library
  project_points  world points to pixels: rotate, translate, divide by the depth
  bilinear_resize 32 color images from 1080 x 1920 to 480 x 640 pixels
  ray_triangle    each ray against each triangle (Moeller-Trumbore), then the nearest hit
  volume_render   density and color samples along each ray to one color and one depth

Usage (slurms/perception_bench.sh does both steps):

  python bench_perception.py run --out RAW/gpu0.json        # one process for each GPU
  python bench_perception.py merge RAW/*.json               # writes results/<gpu>.json

`run` compares each kernel with a NumPy reference in float64 before it measures. One repeat is a loop of
calls between two torch.cuda.synchronize() calls. The loop length is set so that one repeat takes about 50 ms.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import statistics
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
SEED = 0
REPEATS = 60
REPEAT_S = 0.05
WARMUP_S = 1.5
TOLERANCE = 2e-3  # largest absolute difference between float32 on the GPU and float64 in NumPy

# Work of one call, the same on each GPU.
CAMERAS, HEIGHT, WIDTH = 64, 480, 640
POINTS = 16_777_216
COPY_FLOATS = 2**28
IMAGES, IN_H, IN_W, OUT_H, OUT_W = 32, 1080, 1920, 480, 640
RAYS_TRI, TRIANGLES = 32_768, 1_024
RAYS_VOL, SAMPLES = 131_072, 128


# ------------------------------------------------------------------------------------------ kernels


def memory_copy(torch, src, dst):
    return dst.copy_(src)


def camera_rays(torch, uv, f, c):
    d = torch.cat([(uv - c) / f, torch.ones_like(uv[:, :1])], dim=1)
    return d / d.norm(dim=1, keepdim=True)


def pixel_to_ray(torch, uv, f, c, rot):
    """uv (P, 2) pixels, rot (C, 3, 3) world_from_camera. Unit rays (C, P, 3)."""
    d = camera_rays(torch, uv, f, c)
    return sum(d[None, :, k:k + 1] * rot[:, None, :, k] for k in range(3))


def pixel_to_ray_matmul(torch, uv, f, c, rot):
    return camera_rays(torch, uv, f, c) @ rot.transpose(1, 2)


def project_points(torch, x, rot, t, f, c):
    """x (N, 3) world points, rot and t camera_from_world. Pixels (N, 2)."""
    p = x @ rot.T + t
    return p[:, :2] / p[:, 2:] * f + c


def bilinear_resize(torch, img, size):
    return torch.nn.functional.interpolate(img, size=size, mode="bilinear", align_corners=False, antialias=False)


def ray_triangle(torch, o, d, v0, e1, e2):
    """o, d (R, 3); v0, e1, e2 (T, 3). Distance of the nearest hit (R,), inf without a hit."""
    p = torch.cross(d[:, None], e2[None], dim=2)
    det = (e1[None] * p).sum(2)
    inv = 1.0 / det
    s = o[:, None] - v0[None]
    u = (s * p).sum(2) * inv
    q = torch.cross(s, e1[None].expand_as(s), dim=2)
    v = (d[:, None] * q).sum(2) * inv
    t = (e2[None] * q).sum(2) * inv
    hit = (det.abs() > 1e-9) & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-4)
    return torch.where(hit, t, torch.full_like(t, float("inf"))).amin(1)


def volume_render(torch, sigma, rgb, z, delta):
    """sigma (R, S), rgb (R, S, 3), z (S,), delta: one step length. Color (R, 3) and depth (R,)."""
    tau = sigma * delta
    trans = torch.exp(-(torch.cumsum(tau, 1) - tau))
    w = trans * (1.0 - torch.exp(-tau))
    return (w[..., None] * rgb).sum(1), (w * z).sum(1)


# ------------------------------------------------------------------------------------------- inputs


def rotations(rng, n):
    q, r = np.linalg.qr(rng.normal(size=(n, 3, 3)))
    q = q * np.sign(np.diagonal(r, axis1=1, axis2=2))[:, None, :]
    q[np.linalg.det(q) < 0, :, 0] *= -1
    return q


def inputs(rng, small: bool) -> dict:
    """NumPy float32 inputs. small=True gives the sizes of the check against the reference."""
    cams, h, w = (3, 24, 32) if small else (CAMERAS, HEIGHT, WIDTH)
    v, u = np.meshgrid(np.arange(h) + 0.5, np.arange(w) + 0.5, indexing="ij")
    n = 5_000 if small else POINTS
    b, ih, iw = (2, 54, 96) if small else (IMAGES, IN_H, IN_W)
    rt, tr = (300, 64) if small else (RAYS_TRI, TRIANGLES)
    rv, s = (300, 64) if small else (RAYS_VOL, SAMPLES)
    aim = rng.uniform(-1, 1, (rt, 3)) * [1, 1, 0] + [0, 0, 4]
    copy = rng.random(1_000 if small else COPY_FLOATS, dtype=np.float32)
    rays = (np.stack([u, v], -1).reshape(-1, 2), 0.9 * w, np.array([w / 2, h / 2]), rotations(rng, cams))
    data = {
        "memory_copy": (copy, np.zeros_like(copy)),
        "pixel_to_ray": rays,
        "pixel_to_ray_matmul": rays,
        "project_points": (rng.random((n, 3), dtype=np.float32) * 2 - 1,
                           rotations(rng, 1)[0], np.array([0.0, 0.0, 4.0]), 600.0, np.array([320.0, 240.0])),
        "bilinear_resize": (rng.random((b, 3, ih, iw), dtype=np.float32), (24, 32) if small else (OUT_H, OUT_W)),
        "ray_triangle": (np.zeros((rt, 3)), aim / np.linalg.norm(aim, axis=1, keepdims=True),
                         rng.uniform(-1, 1, (tr, 3)) + [0, 0, 4], rng.normal(0, 0.3, (tr, 3)), rng.normal(0, 0.3, (tr, 3))),
        "volume_render": (rng.random((rv, s), dtype=np.float32) * 2, rng.random((rv, s, 3), dtype=np.float32),
                          np.linspace(2, 6, s), 4.0 / (s - 1)),
    }
    return {k: tuple(a.astype(np.float32) if isinstance(a, np.ndarray) else a for a in v) for k, v in data.items()}


def work(data) -> dict:
    """Units of work in one call: bytes, rays, points, images, ray-triangle tests, samples."""
    uv, _, _, rot = data["pixel_to_ray"]
    return {"memory_copy": 2 * data["memory_copy"][0].nbytes,  # one read and one write
            "pixel_to_ray": len(uv) * len(rot), "pixel_to_ray_matmul": len(uv) * len(rot),
            "project_points": len(data["project_points"][0]),
            "bilinear_resize": len(data["bilinear_resize"][0]),
            "ray_triangle": len(data["ray_triangle"][0]) * len(data["ray_triangle"][2]),
            "volume_render": data["volume_render"][0].size}


UNITS = {"memory_copy": "bytes", "pixel_to_ray": "rays", "pixel_to_ray_matmul": "rays", "project_points": "points",
         "bilinear_resize": "images", "ray_triangle": "ray-triangle tests", "volume_render": "samples"}
KERNELS = {"memory_copy": memory_copy, "pixel_to_ray": pixel_to_ray, "pixel_to_ray_matmul": pixel_to_ray_matmul,
           "project_points": project_points, "bilinear_resize": bilinear_resize,
           "ray_triangle": ray_triangle, "volume_render": volume_render}


# --------------------------------------------------------------------------------- NumPy reference


def reference(name, args):
    """An independent float64 computation, written with loops or other formulas than the kernel."""
    a = [x.astype(np.float64) if isinstance(x, np.ndarray) else x for x in args]
    if name == "memory_copy":
        return a[0]
    if name.startswith("pixel_to_ray"):
        uv, f, c, rot = a
        out = np.empty((len(rot), len(uv), 3))
        for i, r in enumerate(rot):
            for j, p in enumerate(uv):
                d = np.array([(p[0] - c[0]) / f, (p[1] - c[1]) / f, 1.0])
                out[i, j] = r @ d / np.sqrt(d @ d)
        return out
    if name == "project_points":
        x, r, t, f, c = a
        k = np.array([[f, 0, c[0]], [0, f, c[1]], [0, 0, 1]])
        h = np.hstack([x, np.ones((len(x), 1))]) @ (k @ np.hstack([r, t[:, None]])).T  # one 3 x 4 matrix
        return h[:, :2] / h[:, 2:]
    if name == "bilinear_resize":
        img, (oh, ow) = a
        ih, iw = img.shape[2:]

        def weights(n_out, n_in):  # one interpolation matrix for each axis
            m = np.zeros((n_out, n_in))
            for i in range(n_out):
                s = min(max((i + 0.5) * n_in / n_out - 0.5, 0), n_in - 1)
                lo = int(s)
                m[i, lo] += 1 - (s - lo)
                m[i, min(lo + 1, n_in - 1)] += s - lo
            return m
        return np.einsum("yi,bcij,xj->bcyx", weights(oh, ih), img, weights(ow, iw))
    if name == "ray_triangle":
        o, d, v0, e1, e2 = a
        best = np.full(len(o), np.inf)
        for i in range(len(o)):  # solve o + t d = v0 + u e1 + v e2 for (t, u, v)
            for j in range(len(v0)):
                m = np.stack([-d[i], e1[j], e2[j]], 1)
                if abs(np.linalg.det(m)) <= 1e-9:
                    continue
                t, u, v = np.linalg.solve(m, o[i] - v0[j])
                if u >= 0 and v >= 0 and u + v <= 1 and t > 1e-4:
                    best[i] = min(best[i], t)
        return best
    sigma, rgb, z, delta = a
    color, depth = np.zeros((len(sigma), 3)), np.zeros(len(sigma))
    for i in range(len(sigma)):
        left = 1.0  # the light that is left in front of the sample
        for s in range(sigma.shape[1]):
            alpha = 1 - np.exp(-sigma[i, s] * delta)
            color[i] += left * alpha * rgb[i, s]
            depth[i] += left * alpha * z[s]
            left *= 1 - alpha
    return color, depth


def to_device(torch, args, device):
    return [torch.from_numpy(np.ascontiguousarray(a)).to(device) if isinstance(a, np.ndarray) else a for a in args]


def check(torch, device) -> dict:
    """Largest absolute difference to the reference for each kernel. Raise if it is over TOLERANCE."""
    errors = {}
    for name, args in inputs(np.random.default_rng(SEED + 1), small=True).items():
        got, want = KERNELS[name](torch, *to_device(torch, args, device)), reference(name, args)
        pairs = zip(got, want) if isinstance(want, tuple) else [(got, want)]
        worst = 0.0
        for g, r in pairs:
            g = g.double().cpu().numpy()
            if not np.array_equal(np.isinf(g), np.isinf(r)):
                raise SystemExit(f"{name}: the kernel and the reference hit different triangles")
            ok = np.isfinite(r)
            worst = max(worst, float(np.abs(g[ok] - r[ok]).max()))
        if worst > TOLERANCE:
            raise SystemExit(f"{name}: difference {worst} to the reference")
        errors[name] = worst
    return errors


# ------------------------------------------------------------------------------------------ measure


def timed(torch, fn, args, calls):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(calls):
        fn(torch, *args)
    torch.cuda.synchronize()
    return time.perf_counter() - t0


def run(out: pathlib.Path) -> None:
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA GPU")
    device = torch.device("cuda:0")
    torch.set_grad_enabled(False)
    prop = torch.cuda.get_device_properties(0)
    result = {"gpu": prop.name, "gpu_memory_gib": round(prop.total_memory / 2**30, 1), "torch": torch.__version__,
              "cuda_of_torch": torch.version.cuda, "numpy": np.__version__, "dtype": "float32", "seed": SEED,
              "max_abs_difference_to_numpy": check(torch, device), "kernels": {}}
    data = inputs(np.random.default_rng(SEED), small=False)
    units = work(data)
    for name, fn in KERNELS.items():
        args = to_device(torch, data[name], device)
        torch.cuda.reset_peak_memory_stats()
        end, one = time.perf_counter() + WARMUP_S, 1.0
        while time.perf_counter() < end:
            one = timed(torch, fn, args, 3) / 3
        calls = max(1, round(REPEAT_S / one))
        ms = sorted(timed(torch, fn, args, calls) / calls * 1e3 for _ in range(REPEATS))
        med = statistics.median(ms)
        result["kernels"][name] = {
            "unit": UNITS[name], "work_per_call": units[name], "calls_per_repeat": calls, "repeats": REPEATS,
            "ms_per_call_median": med, "ms_per_call_p10": ms[REPEATS // 10], "ms_per_call_p90": ms[-REPEATS // 10],
            "per_second": units[name] / med * 1e3, "peak_memory_gib": torch.cuda.max_memory_allocated() / 2**30}
        del args
        torch.cuda.empty_cache()
        print(f"{prop.name}: {name} {med:.3f} ms, {units[name] / med * 1e3:.4g} {UNITS[name]}/s", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")


def merge(files: list[pathlib.Path], results: pathlib.Path) -> pathlib.Path:
    """One file for each GPU type: the median over the GPUs of the node, and the slowest and fastest GPU."""
    raw = [json.loads(f.read_text()) for f in files]
    keys = ("gpu", "gpu_memory_gib", "torch", "cuda_of_torch", "numpy", "dtype", "seed")
    first = {k: raw[0][k] for k in keys}
    if any({k: r[k] for k in keys} != first for r in raw):
        raise SystemExit("the raw files come from different GPU types or software versions")
    merged = {"benchmark": "interactive_math/evidence/bench_perception.py", **first, "gpus_measured": len(raw),
              "protocol": f"one process for each GPU of the node at the same time, {WARMUP_S} s of warm-up, "
                          f"{REPEATS} repeats, torch.cuda.synchronize() around each repeat",
              "max_abs_difference_to_numpy": {k: max(r["max_abs_difference_to_numpy"][k] for r in raw) for k in KERNELS},
              "kernels": {}}
    for name in KERNELS:
        rows = [r["kernels"][name] for r in raw]
        rate = [r["per_second"] for r in rows]
        merged["kernels"][name] = {
            "unit": rows[0]["unit"], "work_per_call": rows[0]["work_per_call"], "repeats": rows[0]["repeats"],
            "per_second_median_gpu": statistics.median(rate), "per_second_slowest_gpu": min(rate),
            "per_second_fastest_gpu": max(rate),
            "ms_per_call_median_gpu": statistics.median(r["ms_per_call_median"] for r in rows),
            "spread_p10_p90_percent": max((r["ms_per_call_p90"] - r["ms_per_call_p10"]) / r["ms_per_call_median"] * 100
                                          for r in rows),
            "peak_memory_gib": max(r["peak_memory_gib"] for r in rows)}
    tag = re.sub(r"[^a-z0-9]+", "_", first["gpu"].lower()).strip("_")
    path = results / f"{tag}.json"
    results.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(merged, indent=1) + "\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run", help="measure the first visible GPU")
    p.add_argument("--out", type=pathlib.Path, required=True)
    p = sub.add_parser("merge", help="combine the raw files of one node")
    p.add_argument("files", type=pathlib.Path, nargs="+")
    p.add_argument("--results", type=pathlib.Path, default=HERE / "results")
    args = parser.parse_args()
    if args.command == "run":
        run(args.out)
    else:
        print(merge(args.files, args.results).name)


if __name__ == "__main__":
    main()
