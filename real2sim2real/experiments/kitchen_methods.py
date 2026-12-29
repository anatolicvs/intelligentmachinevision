"""Train 3DGUT, the rasterizer of NVIDIA 3DGRUT, on one real kitchen, and compare it with a file of our gsplat training.

It measures PSNR, SSIM and LPIPS on 100 hidden photos, and the time of one picture. The step `score` writes
OUT/scores.json. results/kitchen_methods.json names this program as its script, but no step writes that file.

    run="python -m real2sim2real.experiments.kitchen_methods"
    $run folder --photos PHOTOS --model MODEL --points POINTS                       # writes OUT/colmap, needs jpegtran
    $run train --name 3dgut --most 1000000                                          # environment of envs/artifixer.sh
    $run draw --name 3dgut --with 3dgut --trained-with 3DGUT --gaussians OUT/runs/3dgut/gaussians.pt     # the same environment
    $run draw --name ours --with gsplat --gaussians gaussians.pt --minutes 18.7     # any environment with gsplat
    $run score --names ours 3dgut --picture side_by_side.jpg                        # needs lpips and scikit-image
    $run usdz --gaussians OUT/runs/3dgut/gaussians.pt                               # the file for Isaac Sim, environment of envs/artifixer.sh

Every step takes --out, by default $IMV_DATA/real2sim2real/kitchen_methods. The photos are the kitchen of the Eyeful
Tower data set (Meta, MIT licence): PHOTOS holds images_4 of the lenses 13 to 27, MODEL is its folder colmap/sparse/0.
The tower stood at 318 places. The photos of every 16th place stay hidden, and five lenses there make the 100 test
photos. POINTS is an .npz with place (metres, z up) and colour of points in random order, drawn from the surfaces of
mesh.obj of the data set. A gaussians.pt holds means, quats, scales (logarithm), opacities (before the sigmoid), sh0
and, for colours that change with the direction, shN.

Both methods learn one small colour matrix for each lens, because the 15 lenses see colours a little differently. The
test shows each method twice: `raw` is the picture of the renderer. `matrix` is the same picture after one 3 x 4 colour
matrix for each lens, fitted by least squares on all training photos of this lens. No hidden photo takes part in the fit.

`--with gsplat_along_ray` draws a file of 3DGUT with gsplat and its option with_eval3d. Plain rasterization flattens a
Gaussian into the picture, 3DGUT weighs it along the ray of each pixel.
"""
from __future__ import annotations

import argparse
import functools
import itertools
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from real2sim2real.plugins import colmap_bin

GRUT = Path(__file__).resolve().parents[2] / "third_party" / "3DGRUT-ArtiFixer"
WIDTH, HEIGHT = 1456, 2224                                     # the cut that all lenses share
TEST_LENSES = 14, 17, 20, 23, 26
SIZES = {"half": 0.5, "full": 1.0}
NAMES = {"positions": "means", "rotation": "quats", "scale": "scales", "density": "opacities", "features_albedo": "sh0", "features_specular": "shN"}


def folder(a) -> None:
    """The COLMAP folder that 3DGRUT reads: photos, cameras, start points, and which photos stay hidden."""
    world = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])       # y points up in the data set, z in ours
    out, names = a.out / "colmap", sorted(p.name for p in a.photos.glob("*.jpg"))
    hidden = set(sorted({n[3:] for n in names})[7::16])
    names = [n for n in names if n[3:] not in hidden or int(n[:2]) in TEST_LENSES]
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "sparse/0").mkdir(parents=True, exist_ok=True)

    def cut(name: str) -> None:                                # jpegtran cuts a JPEG without packing it again
        subprocess.run(["jpegtran", "-copy", "none", "-perfect", "-crop", f"{WIDTH}x{HEIGHT}+0+0", "-outfile",
                        out / "images" / name, a.photos / name], check=True)
        if name.startswith("16"):                              # the lowest part of lens 16 shows the tower itself
            mask = np.full((HEIGHT, WIDTH), 255, np.uint8)
            mask[int(0.94 * HEIGHT):] = 0
            cv2.imwrite(str(out / "images" / name.replace(".jpg", "_mask.png")), mask)

    with ThreadPoolExecutor(24) as pool:
        list(pool.map(cut, names))
    poses = {i.name: i for i in colmap_bin.read_images(a.model / "images.bin")}
    lenses, cameras = colmap_bin.read_cameras(a.model / "cameras.bin"), []
    for lens in sorted({int(n[:2]) for n in names}):           # 3DGRUT moves the centre of a PINHOLE camera to the middle of the photo, an OPENCV camera keeps it
        one = lenses[next(poses[n].camera_id for n in names if int(n[:2]) == lens)]
        cameras.append(colmap_bin.Camera(lens, "OPENCV", WIDTH, HEIGHT, np.r_[one.params / 4, np.zeros(4)]))
    images = [colmap_bin.Image(k + 1, colmap_bin.rotmat_to_qvec(colmap_bin.qvec_to_rotmat(poses[n].qvec) @ world.T), poses[n].tvec, int(n[:2]), n)
              for k, n in enumerate(names)]
    colmap_bin.write_cameras(out / "sparse/0/cameras.bin", cameras)
    colmap_bin.write_images(out / "sparse/0/images.bin", images)
    points = np.load(a.points)                                 # they are in random order: the first ones cover the whole room
    colmap_bin.write_points3d(out / "sparse/0/points3D.bin", points["place"][:a.start], points["colour"][:a.start])
    split = {"train_ids": [k for k, n in enumerate(names) if n[3:] not in hidden], "test_ids": [k for k, n in enumerate(names) if n[3:] in hidden]}
    (out / "split.json").write_text(json.dumps(split))
    print(f"{len(split['train_ids'])} training photos, {len(split['test_ids'])} hidden photos, {min(a.start, len(points['place'])):,} start points")


def read_folder(out: Path):
    """names, K, T (world to camera), and the numbers of the training photos and of the hidden photos"""
    lenses = colmap_bin.read_cameras(out / "colmap/sparse/0/cameras.bin")
    images = colmap_bin.read_images(out / "colmap/sparse/0/images.bin")
    K = np.array([[[p[0], 0, p[2]], [0, p[1], p[3]], [0, 0, 1]] for p in (lenses[i.camera_id].params for i in images)])
    split = json.loads((out / "colmap/split.json").read_text())
    return [i.name for i in images], K, np.array([i.camera_from_world() for i in images]), split["train_ids"], split["test_ids"]


def photo(out: Path, name: str, scale: float) -> np.ndarray:
    picture = cv2.imread(str(out / "colmap/images" / name))[..., ::-1]
    return cv2.resize(picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else np.ascontiguousarray(picture)


def grut_settings(*changes: str):
    """The settings of the authors for real scenes with the MCMC strategy, and our changes"""
    sys.path.insert(0, str(GRUT))
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    OmegaConf.register_new_resolver("int_list", lambda x: [int(i) for i in x], replace=True)
    import threedgrut.utils.misc                               # noqa: F401  it registers the other words of the settings
    with initialize_config_dir(str(GRUT / "configs"), version_base=None):
        return compose("apps/colmap_3dgut_sparse_mcmc", list(changes))


def train(a) -> None:
    """3DGUT as its authors train it. We only add the colour matrices of the lenses and a test on the hidden photos."""
    run = a.out / "runs" / a.name
    settings = grut_settings(f"path={a.out / 'colmap'}", f"train_test_split_file={a.out / 'colmap/split.json'}", f"out_dir={a.out / 'runs'}",
                             f"experiment_name={a.name}", f"n_iterations={a.steps}", f"strategy.add.max_n_gaussians={a.most}", "log_frequency=100",
                             "val_frequency=5000", "test_last=false", "export_ingp.enabled=false", f"checkpoint.iterations=[{a.steps}]", *a.set)
    from threedgrut.datasets.dataset_colmap import ColmapDataset
    from threedgrut.trainer import Trainer3DGRUT
    from torch.utils.data import default_collate
    from torch.utils.tensorboard import SummaryWriter
    reload = ColmapDataset.reload

    def reload_with_masks(photos):                             # 3DGRUT takes the hidden photos out of its list of photos, but leaves them in its list of masks
        reload(photos)
        photos.mask_paths = photos.mask_paths[photos.indices]
    ColmapDataset.reload = reload_with_masks

    class Trainer(Trainer3DGRUT):
        def init_dataloaders(self, settings):
            super().init_dataloaders(settings)
            self.matrix = torch.nn.Parameter(torch.zeros(28, 3, 4, device="cuda"))
            self.learn_matrix = torch.optim.Adam([self.matrix], lr=1e-3)
            give = self.train_dataset.get_gpu_batch_with_intrinsics

            def remember_lens(batch):
                self.lens = int(batch["intr"][0])
                return give(batch)
            self.train_dataset.get_gpu_batch_with_intrinsics = remember_lens

        def init_experiments_tracking(self, settings):
            super().init_experiments_tracking(settings)
            self.tracking.writer = SummaryWriter(str(a.tensorboard / a.name))

        def coloured(self, picture, lens):
            m = self.matrix[lens]
            return picture + picture @ m[:, :3].T + m[:, 3]

        def get_losses(self, photo, pictures):
            if self.matrix.grad is not None:                   # the gradient of the last step
                self.learn_matrix.step()
                self.learn_matrix.zero_grad()
            losses = super().get_losses(photo, {**pictures, "pred_rgb": self.coloured(pictures["pred_rgb"], self.lens)})
            losses["total_loss"] = losses["total_loss"] + 0.01 * self.matrix.pow(2).sum()
            return losses

        @torch.no_grad()
        def run_validation_pass(self, settings):
            psnr = []
            for k in range(len(self.val_dataset)):
                batch = self.val_dataset.get_gpu_batch_with_intrinsics(default_collate([self.val_dataset[k]]))
                picture = self.coloured(self.model(batch)["pred_rgb"], int(self.val_dataset.get_intrinsics_idx(k))).clamp(0, 1)
                psnr.append(-10 * torch.log10((picture - batch.rgb_gt).square().mean()).item())
            self.tracking.writer.add_scalar("hidden/psnr", np.mean(psnr), self.global_step)
            print(f"step {self.global_step}: {self.model.num_gaussians:,} Gaussians, PSNR of hidden places {np.mean(psnr):.2f} dB, "
                  f"{time.time() - start:.0f} s, {torch.cuda.max_memory_allocated() / 1e9:.0f} GB", flush=True)

    start = time.time()
    trainer = Trainer(settings)
    trainer.run_training()
    trainer.run_validation_pass(settings)
    seconds = time.time() - start
    parts = {ours: getattr(trainer.model, theirs).detach().cpu() for theirs, ours in NAMES.items()}
    torch.save({**parts, "matrix": trainer.matrix.detach().cpu(), "minutes": seconds / 60}, run / "gaussians.pt")
    print(f"{len(parts['means']):,} Gaussians in {seconds / 60:.1f} minutes", flush=True)


def read_gaussians(path: Path) -> dict:
    """Means, quaternions, log of the sizes, opacities before the sigmoid, and colours: (N, 1 + more, 3) numbers"""
    d = {k: v.cuda() for k, v in torch.load(path, weights_only=False).items() if torch.is_tensor(v)}
    n = len(d["means"])
    d["colours"] = torch.cat([d["sh0"].reshape(n, 1, 3)] + ([d["shN"].reshape(n, -1, 3)] if "shN" in d and d["shN"].any() else []), 1)
    return d


def usdz(a) -> None:
    """The scene for Isaac Sim: a NuRec volume. The exporter of 3DGRUT writes it, our plugin keeps the world of the room (metres, z up)."""
    from real2sim2real.core.gaussian_data import GaussianData
    from real2sim2real.plugins.export_isaac import write_nurec_usdz
    d = {k: v.cpu().numpy() for k, v in read_gaussians(a.gaussians).items()}
    g = GaussianData(d["means"], d["quats"], d["scales"], d["opacities"].flatten(), d["colours"], round(d["colours"].shape[1] ** 0.5) - 1)
    print(write_nurec_usdz(a.gaussians.with_name("kitchen.usdz"), g))


def with_gsplat(d: dict, along_ray: bool = False):
    """Plain rasterization flattens each Gaussian into the picture. `along_ray` weighs it in the room, along the ray of each pixel, as 3DGUT does."""
    import gsplat
    degree = round(d["colours"].shape[1] ** 0.5) - 1

    def draw(K, T, w, h):
        return gsplat.rasterization(d["means"], d["quats"], d["scales"].exp(), d["opacities"].flatten().sigmoid(), d["colours"], T[None], K[None], w, h,
                                    sh_degree=degree, packed=not along_ray, with_eval3d=along_ray)[0][0]
    return draw


def with_3dgut(d: dict):
    settings = grut_settings("path=none")
    from threedgrut.datasets.dataset_colmap import ColmapDataset
    from threedgrut.datasets.protocols import Batch
    from threedgrut.model.model import MixtureOfGaussians
    model, n = MixtureOfGaussians(settings), len(d["means"])
    model.n_active_features = round(d["colours"].shape[1] ** 0.5) - 1
    more = torch.zeros(n, 15, 3, device="cuda")
    more[:, :d["colours"].shape[1] - 1] = d["colours"][:, 1:]
    parts = {"positions": d["means"], "rotation": d["quats"], "scale": d["scales"], "density": d["opacities"].reshape(n, 1),
             "features_albedo": d["colours"][:, 0], "features_specular": more.reshape(n, 45)}
    for name, x in parts.items():
        setattr(model, name, torch.nn.Parameter(x, requires_grad=False))

    @functools.lru_cache(40)
    def rays(fx, fy, cx, cy, w, h):                            # one ray through the centre of each pixel
        lens, o, r, _ = ColmapDataset._create_perspective_camera(np.array([fx, fy, cx, cy, 0, 0, 0, 0]), w, h)
        return lens, o.cuda(), r.cuda()

    def draw(K, T, w, h):
        lens, o, r = rays(*(float(x) for x in (K[0, 0], K[1, 1], K[0, 2], K[1, 2])), w, h)
        return model(Batch(rays_ori=o, rays_dir=r, T_to_world=torch.linalg.inv(T)[None], intrinsics_OpenCVPinholeCameraModelParameters=lens))["pred_rgb"][0]
    return draw


@torch.no_grad()
def draw(a) -> None:
    """The time of one picture, the colour matrices, and the pictures of the hidden photos in both sizes."""
    names, K, T, training, hidden = read_folder(a.out)
    d = read_gaussians(a.gaussians)
    picture = {"gsplat": with_gsplat, "gsplat_along_ray": functools.partial(with_gsplat, along_ray=True), "3dgut": with_3dgut}[a.renderer](d)
    K, T = (torch.tensor(x, dtype=torch.float32, device="cuda") for x in (K, T))
    small = torch.tensor([[0.5], [0.5], [1]], device="cuda")
    out = a.out / "pictures" / a.name
    out.mkdir(parents=True, exist_ok=True)

    wide, times = torch.tensor([[741.0, 0, 640], [0, 741, 360], [0, 0, 1]], device="cuda"), []
    for k in hidden[2::24]:                                    # five places of the tower, five lenses
        some = []
        for _ in range(60):
            torch.cuda.synchronize()
            start = time.perf_counter()
            picture(wide, T[k], 1280, 720)
            torch.cuda.synchronize()
            some.append(1000 * (time.perf_counter() - start))
        times.append(float(np.median(some[10:])))              # the first ten warm up

    matrix = {}
    for lens in TEST_LENSES:
        some = [k for k in training if int(names[k][:2]) == lens]
        left, right = torch.zeros(4, 4, dtype=torch.float64, device="cuda"), torch.zeros(4, 3, dtype=torch.float64, device="cuda")
        with ThreadPoolExecutor(16) as pool:
            for k, true in zip(some, pool.map(lambda k: photo(a.out, names[k], 0.5), some)):
                x = picture(K[k] * small, T[k], WIDTH // 2, HEIGHT // 2).reshape(-1, 3)
                x, y = torch.cat([x, torch.ones_like(x[:, :1])], 1), torch.tensor(true, device="cuda").reshape(-1, 3) / 255
                left, right = left + (x.T @ x).double(), right + (x.T @ y).double()
        matrix[lens] = torch.linalg.solve(left, right).T.float()

    byte = lambda x: (255 * x.clamp(0, 1)).round().byte().cpu().numpy()
    for size, s in SIZES.items():
        w, h = int(WIDTH * s), int(HEIGHT * s)
        both = {v: np.lib.format.open_memmap(out / f"{v}_{size}.npy", "w+", np.uint8, (len(hidden), h, w, 3)) for v in ("raw", "matrix")}
        for i, k in enumerate(hidden):
            p, m = picture(K[k] * (small if s < 1 else 1), T[k], w, h), matrix[int(names[k][:2])]
            both["raw"][i], both["matrix"][i] = byte(p), byte(p @ m[:, :3].T + m[:, 3])
    saved = torch.load(a.gaussians, weights_only=False)
    numbers = 11 + 3 * d["colours"].shape[1]
    (out / "about.json").write_text(json.dumps({
        "trained_with": a.trained_with, "drawn_with": a.renderer, "gaussians": len(d["means"]), "numbers_per_gaussian": numbers,
        "megabytes": round(4e-6 * numbers * len(d["means"]), 1), "training_minutes": a.minutes or round(saved.get("minutes", 0), 1) or None,
        "ms_per_picture_1280x720": round(float(np.median(times)), 2), "ms_at_five_places": [round(t, 2) for t in times],
        "gpu": torch.cuda.get_device_name(0), "matrix": {k: m.cpu().numpy().round(4).tolist() for k, m in matrix.items()}}))
    print(a.name, f"{len(d['means']):,} Gaussians, one picture in {np.median(times):.2f} ms", [round(t, 2) for t in times])


def side_by_side(a, names: list, hidden: list, psnr: dict) -> None:
    """The worst, a middle and the best hidden photo beside the first two methods, --names OURS 3DGUT. The right half shows the window where the two differ most."""
    drawn = {n: np.load(a.out / "pictures" / n / "matrix_full.npy", mmap_mode="r") for n in a.names[:2]}
    order, rows = np.argsort(sum(psnr[n, "matrix", "full"] for n in drawn)), []
    for i in (order[0], order[len(order) // 2], order[-1]):
        three = [photo(a.out, names[hidden[i]], 1.0)] + [p[i] for p in drawn.values()]
        apart = cv2.boxFilter(np.abs(three[1].astype(np.float32) - three[2]).mean(2), -1, (550, 550))[275:-275, 275:-275]
        y, x = np.unravel_index(apart.argmax(), apart.shape)
        texts = ["photo " + names[hidden[i]][:-4]] + [f"{word}  {psnr[n, 'matrix', 'full'][i]:.1f} dB" for n, word in zip(drawn, ("gsplat", "3DGUT"))]
        row = [cv2.resize(p, (360, 550), interpolation=cv2.INTER_AREA) for p in three] + [np.ascontiguousarray(p[y:y + 550, x:x + 550]) for p in three]
        for p in row[:3]:                                      # the frame shows where the window lies
            cv2.rectangle(p, (x * 360 // WIDTH, y * 550 // HEIGHT), ((x + 550) * 360 // WIDTH, (y + 550) * 550 // HEIGHT), (255, 255, 255), 2)
        for p, text in zip(row, texts * 2):
            cv2.putText(p, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(p, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        rows.append(np.hstack([np.pad(p, ((4, 4), (4, 4), (0, 0)), constant_values=255) for p in row]))
    cv2.imwrite(str(a.picture), np.vstack(rows)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])


def score(a) -> None:
    """PSNR, SSIM and LPIPS (AlexNet) of the hidden photos, one row for each method and version"""
    import lpips
    from skimage.metrics import structural_similarity
    names, _, _, _, hidden = read_folder(a.out)
    like, rows, each = lpips.LPIPS(net="alex", verbose=False).cuda(), {}, {}
    tensor = lambda x: torch.tensor(np.ascontiguousarray(x), device="cuda").permute(2, 0, 1)[None] / 127.5 - 1
    for size, s in SIZES.items():
        with ThreadPoolExecutor(16) as pool:
            photos = list(pool.map(lambda k: photo(a.out, names[k], s), hidden))
            for name, version in itertools.product(a.names, ("raw", "matrix")):
                p = np.load(a.out / "pictures" / name / f"{version}_{size}.npy")
                psnr = np.array(list(pool.map(lambda i: -10 * np.log10(np.mean((p[i] / 255.0 - photos[i] / 255.0) ** 2)), range(len(p)))))
                ssim = np.mean(list(pool.map(lambda i: structural_similarity(p[i], photos[i], channel_axis=2), range(len(p)))))
                with torch.no_grad():
                    far = np.mean([like(tensor(x), tensor(y)).item() for x, y in zip(p, photos)])
                each[name, version, size] = psnr
                about = json.loads((a.out / "pictures" / name / "about.json").read_text())
                row = rows.setdefault((name, version), {"method": name, "version": version, **{k: v for k, v in about.items() if k != "matrix"}})
                row |= {f"psnr_{size}": round(float(psnr.mean()), 2), f"worst_psnr_{size}": round(float(psnr.min()), 2),
                        f"worst_photo_{size}": names[hidden[int(psnr.argmin())]], f"ssim_{size}": round(float(ssim), 4), f"lpips_{size}": round(float(far), 4)}
                print(f"{name:30} {version:6} {size}: PSNR {psnr.mean():.2f} (worst {psnr.min():.2f})  SSIM {ssim:.4f}  LPIPS {far:.4f}", flush=True)
    (a.out / "scores.json").write_text(json.dumps({"rows": list(rows.values()), "psnr_of_each_photo": {" ".join(k): v.round(2).tolist() for k, v in each.items()}}, indent=1))
    if a.picture:
        side_by_side(a, names, hidden, each)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    data = Path(os.environ.get("IMV_DATA", "data"))
    parser.add_argument("step", choices=["folder", "train", "draw", "score", "usdz"])
    parser.add_argument("--out", type=Path, default=data / "real2sim2real/kitchen_methods")
    parser.add_argument("--photos", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--points", type=Path)
    parser.add_argument("--start", type=int, default=800_000, help="number of start points")
    parser.add_argument("--name")
    parser.add_argument("--most", type=int, default=1_000_000, help="the most Gaussians that the training may use; 1,000,000 is the setting of the authors")
    parser.add_argument("--steps", type=int, default=30_000)
    parser.add_argument("--set", nargs="*", default=[], help="more settings of 3DGRUT, for example optimizer.type=selective_adam")
    parser.add_argument("--tensorboard", type=Path, default=data / "tensorboard/real2sim2real_kitchen")
    parser.add_argument("--with", dest="renderer", choices=["gsplat", "gsplat_along_ray", "3dgut"])
    parser.add_argument("--trained-with", default="gsplat")
    parser.add_argument("--gaussians", type=Path)
    parser.add_argument("--minutes", type=float, help="training time, if the file does not hold it")
    parser.add_argument("--names", nargs="+")
    parser.add_argument("--picture", type=Path)
    a = parser.parse_args()
    {"folder": folder, "train": train, "draw": draw, "score": score, "usdz": usdz}[a.step](a)


if __name__ == "__main__":
    main()
