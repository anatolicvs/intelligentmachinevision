"""PSNR, SSIM, LPIPS and seconds of several ways to a splat of the same room, scored on the same hidden photos.

    $IMV_DATA/anysplat/venv/bin/python -m real2sim2real.experiments.splat_methods --run RUN --out results/splat_methods_kitchen.json

RUN is a finished run of the 3DGRUT and ArtiFixer steps: colmap/ (photos, cameras, points), train_images.txt,
test_images.txt and the pictures of both splats. The methods:

    anysplat         one pass of AnySplat over N photos; it gets no camera (integrations/anysplat)
    anysplat_tuned   the same splat, then trained on the N photos with their COLMAP cameras
    gsplat           trained from the COLMAP points of all training photos, on N photos or on all
    3dgut            NVIDIA 3DGRUT on all training photos (pictures of RUN)
    artifixer        its hidden views after the video model (pictures of RUN)
    artifixer3d      a new 3DGUT scene, trained on repaired views (pictures of RUN)

AnySplat reads squares of 448 x 448, so every method is scored on that square of each hidden photo. AnySplat makes
its own world: a similarity transform from the N cameras takes the hidden cameras into it. The seconds of one method
include the steps that it builds on. Needs a GPU with bfloat16.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from integrations.anysplat import geometry as G
from integrations.anysplat import gsplat_fit as GF
from integrations.anysplat import metrics as M
from integrations.anysplat import upstream as U
from real2sim2real.plugins import colmap_bin as B

PRE = {"3dgut": "prep/*/recon_results/*/reconstruction/*/ours_10000/renders", "artifixer": "fix/first/*/*/frames/batch_0000/pred",
       "artifixer3d": "artifixer3d/recon_results/*/artifixer3d/*/ours_30000/renders"}


def spread(centres: np.ndarray, n: int) -> list[int]:
    """n cameras far from each other: start in the middle, then always take the one farthest from all chosen."""
    chosen = [int(np.argmin(np.linalg.norm(centres - centres.mean(0), axis=1)))]
    while len(chosen) < min(n, len(centres)):
        d = np.linalg.norm(centres[:, None] - centres[chosen][None], axis=2).min(1)
        chosen.append(int(np.argmax(d)))
    return sorted(chosen)


def init_from_points(xyz: np.ndarray, rgb: np.ndarray, degree: int = 3) -> dict:
    """One Gaussian for each COLMAP point; its size is the mean distance to the three nearest points."""
    p = torch.as_tensor(xyz, dtype=torch.float32, device="cuda")
    near = torch.cat([torch.cdist(q, p).topk(4, largest=False).values[:, 1:].mean(1) for q in p.split(4096)]).clamp_min(1e-4)
    sh = np.zeros((len(xyz), (degree + 1) ** 2, 3), np.float32)
    sh[:, 0] = (rgb / 255.0 - 0.5) / GF.SH_C0
    return {"means": xyz.astype(np.float32), "scales": near.log().cpu().numpy()[:, None].repeat(3, 1),
            "quats": np.tile(np.array([1, 0, 0, 0], np.float32), (len(xyz), 1)),
            "opacities": np.full(len(xyz), math.log(0.1 / 0.9), np.float32), "sh": sh}


class Bench:
    def __init__(self, run: Path):
        self.run = run
        names = lambda f: (run / f).read_text().split()
        cam = next(iter(B.read_cameras(run / "colmap/sparse/0/cameras.bin").values()))
        poses = {i.name: np.linalg.inv(i.camera_from_world()) for i in B.read_images(run / "colmap/sparse/0/images.bin")}
        order = {n: i for i, n in enumerate(sorted(poses))}
        self.train, self.test = names("train_images.txt"), names("test_images.txt")
        self.index = [order[n] for n in self.test]
        self.T_train, self.T_test = (np.stack([poses[n] for n in x]) for x in (self.train, self.test))
        load = lambda f: U.preprocess(np.asarray(Image.open(f).convert("RGB")))
        self.photos = torch.stack([load(run / "colmap/images" / n)[0] for n in self.train]).cuda()
        self.truth = torch.stack([load(run / "colmap/images" / n)[0] for n in self.test]).cuda()
        self.K = load(run / "colmap/images" / self.test[0])[1] @ cam.K()
        self.points = B.read_points3d(run / "colmap/sparse/0/points3D.bin")
        self.lpips, self.load, self.rows, self.pictures = M.Lpips("cuda"), load, [], {}

    def score(self, method: str, photos: int, seconds: float | None, picture, **more) -> dict:
        """picture(i) -> (3, 448, 448) of hidden view i."""
        psnr, ssim, lp = [], [], []
        for i in range(len(self.test)):
            p, g = picture(i).clamp(0, 1).float(), self.truth[i]
            psnr.append(-10 * math.log10(max(float(((p - g) ** 2).mean()), 1e-10)))
            ssim.append(float(GF.ssim_torch(p[None], g[None])))
            lp.append(float(np.asarray(self.lpips(p[None], g[None])).reshape(-1)[0]))
            if i == len(self.test) // 3:
                self.pictures[f"{method}_{photos}"] = (p.cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
        row = {"method": method, "photos": photos, "seconds": None if seconds is None else round(seconds, 2), "psnr": float(np.mean(psnr)),
               "ssim": float(np.mean(ssim)), "lpips": float(np.mean(lp)), "psnr_per_view": [round(x, 2) for x in psnr], **more}
        self.rows.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "psnr_per_view"}), flush=True)
        return row

    def ready_made(self) -> None:
        seconds = json.loads((self.run / "summary.json").read_text())["seconds"]
        cost = {"3dgut": ["3DGRUT training, 10,000 steps"], "artifixer": ["3DGRUT training, 10,000 steps", "ArtiFixer, 318 views"],
                "artifixer3d": ["3DGRUT training, 10,000 steps", "ArtiFixer, 318 views", "ArtiFixer3D, 30,000 steps"]}
        for method, pattern in PRE.items():
            folder = next(self.run.glob(pattern))
            self.score(method, len(self.train), sum(seconds[k] for k in cost[method]), lambda i: self.load(folder / f"{self.index[i]:05d}.png")[0].cuda())

    def anysplat(self, model, n: int, steps: int) -> None:
        pick = spread(self.T_train[:, :3, 3], n)
        rec = U.reconstruct(model, self.photos[pick])
        T = self.T_train[pick]
        s, R, t = G.umeyama_sim3(T[:, :3, 3], rec.T_wc[:, :3, 3])
        err = G.pose_errors_after_sim3(T, rec.T_wc)
        move = lambda poses: np.stack([G.apply_sim3_to_pose(s, R, t, p) for p in poses])
        into, K = move(self.T_test), rec.K.mean(0)
        draw = lambda i: U.render(model, rec.gaussians, into[i:i + 1], K[None], 448, 448)[0][0]
        self.score("anysplat", n, rec.seconds, draw, gaussians=rec.n_gaussians, peak_mem_gb=round(rec.peak_mem_gb, 1),
                   camera_turn_error_deg=round(float(err["rot_err_mean_deg"]), 2), camera_place_error_m=round(float(err["ate_rmse_m"]), 3),
                   focal_error=round(float(rec.K[:, 0, 0].mean() / self.K[0, 0] - 1), 3))
        self.fit("anysplat_tuned", GF.init_from_anysplat(rec.gaussians), pick, move(T), into, steps, densify=False, before=rec.seconds)

    def fit(self, method: str, init: dict, pick, T, T_test, steps: int, densify: bool, before: float = 0.0) -> None:
        def evaluate(render):
            self._render = render
            return {}
        t0 = time.time()
        hist = GF.fit(init, self.photos[pick], T, self.K, evaluate, steps, [steps], densify, background=(0.0, 0.0, 0.0), batch=min(4, len(pick)))
        wall = time.time() - t0
        self.score(method, len(pick), before + hist[-1]["fit_seconds"], lambda i: self._render(T_test[i:i + 1], self.K)[0],
                   gaussians=hist[-1]["n_gaussians"], steps=steps, wall_seconds=round(wall, 1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--photos", type=int, nargs="+", default=[8, 16, 32, 64])
    ap.add_argument("--steps", type=int, default=10000, help="views seen by gsplat")
    ap.add_argument("--tune-steps", type=int, default=3000)
    ap.add_argument("--pictures", type=Path)
    a = ap.parse_args()
    b = Bench(a.run)
    b.ready_made()
    model, info = U.load_model("cuda")
    for n in a.photos:
        b.anysplat(model, n, a.tune_steps)
        torch.cuda.empty_cache()
    del model
    torch.cuda.empty_cache()
    init = init_from_points(*b.points)
    centres = b.T_train[:, :3, 3]
    for n in (*a.photos, len(b.train)):
        pick = spread(centres, n)
        b.fit("gsplat", init, pick, b.T_train[pick], b.T_test, a.steps, densify=True)
    a.out.write_text(json.dumps({"scene": "Eyeful Tower kitchen (MIT)", "hidden_photos": len(b.test), "training_photos": len(b.train),
                                 "square": 448, "gpu": torch.cuda.get_device_name(0), "note": "gsplat with few photos still starts from points of all training photos, at their known cameras",
                                 "anysplat_revision": info["hf_revision"], "rows": b.rows}, indent=1) + "\n")
    if a.pictures:
        a.pictures.mkdir(parents=True, exist_ok=True)
        b.pictures["photo"] = (b.truth[len(b.test) // 3].cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
        for name, p in b.pictures.items():
            Image.fromarray(p).save(a.pictures / f"{name}.png")


if __name__ == "__main__":
    main()
