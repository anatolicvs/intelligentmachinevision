"""PSNR, SSIM, LPIPS and seconds of many ways from one phone video to a splat, on the same hidden photos.

    python -m real2sim2real.experiments.splat_race photos  SCENE RACE      # any environment with Pillow
    python -m real2sim2real.experiments.splat_race METHOD  RACE            # the environment of the method
    python -m real2sim2real.experiments.splat_race score   RACE            # the environment of AnySplat (LPIPS)

`photos` cuts a square out of each photo and hides every eighth one. Each METHOD reads the other photos, builds a
splat and draws the hidden views. `score` compares all drawings with the hidden photos at 224 x 224 pixels and writes
RACE/race.json. tutorial_results.py puts its rows into results/splat_race.json.

    METHOD      what it gets                          environment ($IMV_DATA/...)
    gsplat      photos, cameras, COLMAP points        anysplat/venv
    splatfacto  the same, trained by nerfstudio       nerfstudio/venv
    splatfacto_poses      the same, cameras may move  nerfstudio/venv
    anysplat    photos only                           anysplat/venv
    recosplat   photos, cameras; 8 photos at a time   recosplat/venv
    recosplat_own_poses   photos, focal length        recosplat/venv
    rememsplat  photos, cameras, a rough depth        rememsplat/venv
    tokengs     the same; 50 tuning steps at the end  the environment of third_party/TokenGS, weights in $TOKENGS_WEIGHTS
    tokengs_raw the same, without the tuning          the same

The drawings of 3DGUT and ArtiFixer3D come from the finished scene. Every method gets the photos that the stage
recon.3dgrut prepared (SCENE/recon/recon.3dgrut/artifixer_scene), not the raw photos of the phone.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

BIG, SIDE, EVERY = 448, 224, 8


def square(picture: Image.Image, side: int = BIG) -> np.ndarray:
    """The square in the middle of a picture."""
    w, h = picture.size
    s = min(w, h)
    box = ((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)
    return np.asarray(picture.crop(box).resize((side, side), Image.LANCZOS))


def square_camera(K: np.ndarray, w: int, h: int, side: int = BIG) -> np.ndarray:
    """The camera matrix that belongs to `square`."""
    s, K = min(w, h), K.copy()
    K[0, 2] -= (w - s) // 2
    K[1, 2] -= (h - s) // 2
    K[:2] *= side / s
    return K


def photos(scene: Path, race: Path) -> None:
    from real2sim2real.core.bundle import SceneBundle
    from real2sim2real.plugins.poses import read_cameras
    metric = SceneBundle(scene).stage_dir("metric")
    root = scene / "recon/recon.3dgrut/artifixer_scene/scene"
    part = json.loads((root / "split.json").read_text())["test"]["scene"]
    info = json.loads((root / part["transforms_path"]).read_text())
    files = [root / part["image_root"] / f["file_path"] for f in info["frames"]]
    T_cw = read_cameras(metric / "cameras.json")["T_cw"]
    if len(T_cw) != len(files):
        raise SystemExit("some photos have no camera; the race needs a camera for each photo")
    w, h, s = info["w"], info["h"], min(info["w"], info["h"])
    K = np.array([[info["fl_x"], 0, info["cx"]], [0, info["fl_y"], info["cy"]], [0, 0, 1.0]])
    depth = [Image.open(metric / f"depth/Depth_{i + 1:06d}.png").resize((w, h), Image.NEAREST) for i in range(len(files))]
    depth = np.stack([np.asarray(d, np.float32)[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s] for d in depth]) / 1000
    pick, points = np.arange(BIG) * s // BIG, np.load(metric / "points.npz")
    race.mkdir(parents=True, exist_ok=True)
    np.savez(race / "photos.npz", rgb=np.stack([square(Image.open(f).convert("RGB")) for f in files]), K=square_camera(K, w, h),
             T_wc=np.linalg.inv(T_cw), depth=depth[:, pick][:, :, pick], points=points["xyz"], colors=points["rgb"])
    for name, stage, pattern in (("3dgut", "recon", "recon.3dgrut/**/ours_10000/renders"), ("artifixer3d", "refine", "**/ours_30000/renders")):
        folder = next(iter(sorted((scene / stage).glob(pattern))), None)
        if folder:
            save(race, name, [square(Image.open(folder / f"{i:05d}.png").convert("RGB"), SIDE) for i in range(0, len(files), EVERY)], None)


def save(race: Path, name: str, drawings, seconds: float | None, **more) -> None:
    np.savez_compressed(race / f"{name}.npz", drawings=np.stack(drawings).astype(np.uint8))
    (race / f"{name}.json").write_text(json.dumps({"seconds": seconds, **more}))
    print(name, {"seconds": seconds, **more}, flush=True)


def to_uint8(pictures) -> np.ndarray:
    """(V, 3, H, W) in 0..1 to (V, 224, 224, 3) in 0..255."""
    import torch
    small = torch.nn.functional.interpolate(pictures.clamp(0, 1).float(), size=(SIDE, SIDE), mode="area")
    return (small.permute(0, 2, 3, 1).cpu().numpy() * 255).round()


def load(race: Path):
    import torch
    d = np.load(race / "photos.npz")
    hidden = np.arange(len(d["rgb"])) % EVERY == 0
    tensor = torch.from_numpy(d["rgb"][~hidden].transpose(0, 3, 1, 2).copy()).float().cuda() / 255
    return d, hidden, tensor


def anysplat(race: Path) -> None:
    from integrations.anysplat import geometry as G
    from integrations.anysplat import upstream as U
    d, hidden, images = load(race)
    images = images[np.round(np.linspace(0, len(images) - 1, 64)).astype(int)]          # AnySplat gets 64 of the photos
    T = d["T_wc"][~hidden][np.round(np.linspace(0, (~hidden).sum() - 1, 64)).astype(int)]
    model, _ = U.load_model("cuda")
    U.reconstruct(model, images[:8])                                                    # the first call also compiles
    r = U.reconstruct(model, images)
    s, R, t = G.umeyama_sim3(T[:, :3, 3], r.T_wc[:, :3, 3])                             # our world to the world of AnySplat
    into = np.stack([G.apply_sim3_to_pose(s, R, t, x) for x in d["T_wc"][hidden]])
    out = [U.render(model, r.gaussians, into[i:i + 1], r.K.mean(0)[None], BIG, BIG)[0] for i in range(len(into))]
    import torch
    save(race, "anysplat", to_uint8(torch.cat(out)), r.seconds, photos=64, gaussians=r.n_gaussians, peak_gb=round(r.peak_mem_gb, 1))


def gsplat(race: Path) -> None:
    import torch

    from integrations.anysplat import gsplat_fit as GF
    from real2sim2real.experiments.splat_methods import init_from_points
    d, hidden, images = load(race)
    keep = {}
    hist = GF.fit(init_from_points(d["points"], d["colors"]), images, d["T_wc"][~hidden], d["K"],
                  lambda render: keep.update(render=render) or {}, 10000, [10000], True, background=(0.0, 0.0, 0.0), batch=4)
    out = torch.cat([keep["render"](d["T_wc"][hidden][i:i + 1], d["K"]) for i in range(hidden.sum())])
    save(race, "gsplat", to_uint8(out), hist[-1]["fit_seconds"], photos=len(images), gaussians=hist[-1]["n_gaussians"])


def splatfacto(race: Path, move_cameras: bool = False) -> None:
    """Nerfstudio's splat trainer. By default it turns, centres and rescales the world; a robot needs metres, so we stop that."""
    import subprocess

    import torch
    name = "splatfacto_poses" if move_cameras else "splatfacto"
    d, home = np.load(race / "photos.npz"), race / name
    (home / "images").mkdir(parents=True, exist_ok=True)
    frames = []
    for i, (rgb, T) in enumerate(zip(d["rgb"], d["T_wc"])):
        file = f"images/frame_{'eval' if i % EVERY == 0 else 'train'}_{i:05d}.png"
        Image.fromarray(rgb).save(home / file)
        frames.append({"file_path": file, "transform_matrix": (T @ np.diag([1.0, -1, -1, 1])).tolist()})    # its cameras look along -z
    lines = [f"{x:.6f} {y:.6f} {z:.6f} {r} {g} {b}" for (x, y, z), (r, g, b) in zip(d["points"], d["colors"].astype(int))]
    fields = "".join(f"property float {c}\n" for c in "xyz") + "".join(f"property uchar {c}\n" for c in ("red", "green", "blue"))
    (home / "points.ply").write_text(f"ply\nformat ascii 1.0\nelement vertex {len(lines)}\n{fields}end_header\n" + "\n".join(lines) + "\n")
    K = d["K"]
    (home / "transforms.json").write_text(json.dumps({
        "camera_model": "OPENCV", "fl_x": K[0, 0], "fl_y": K[1, 1], "cx": K[0, 2], "cy": K[1, 2], "w": BIG, "h": BIG,
        "orientation_override": "none", "ply_file_path": "points.ply", "frames": frames}))
    t = time.time()
    subprocess.run([str(Path(sys.executable).parent / "ns-train"), "splatfacto", "--output-dir", str(home / "out"), "--experiment-name", "run",
                    "--timestamp", "0", "--max-num-iterations", "10000", "--steps-per-eval-image", "0", "--steps-per-eval-all-images", "0",
                    "--vis", "tensorboard", "--pipeline.model.background-color", "black",
                    "--pipeline.model.camera-optimizer.mode", "SO3xR3" if move_cameras else "off",
                    "nerfstudio-data", "--data", str(home), "--eval-mode", "filename", "--orientation-method", "none",
                    "--center-method", "none", "--auto-scale-poses", "False"], check=True)
    seconds = time.time() - t
    from nerfstudio.utils.eval_utils import eval_setup
    _, pipeline, _, _ = eval_setup(home / "out/run/splatfacto/0/config.yml", test_mode="test")
    world = pipeline.datamanager.train_dataparser_outputs
    if world.dataparser_scale != 1 or not np.allclose(world.dataparser_transform, np.eye(4)[:3]):
        raise SystemExit("nerfstudio changed the world: the splat is not in metres")
    cameras = pipeline.datamanager.eval_dataset.cameras.to("cuda")
    out = torch.stack([pipeline.model.get_outputs_for_camera(cameras[i:i + 1])["rgb"] for i in range(len(cameras))])
    save(race, name, to_uint8(out.permute(0, 3, 1, 2)), seconds, photos=len(frames) - len(cameras), gaussians=pipeline.model.num_points,
         seconds_include_start=True)


def recosplat(race: Path, own_poses: bool = False) -> None:
    import torch

    from integrations.anysplat import geometry as G
    from perception.recosplat import upstream as U
    d, hidden, images = load(race)
    images = torch.nn.functional.interpolate(images, size=(U.SIDE, U.SIDE), mode="area")
    K, T, H = d["K"] / np.array([[BIG], [BIG], [1]]), d["T_wc"][~hidden], d["T_wc"][hidden]
    model = U.load_model("cuda")
    U.set_mode(model, "unposed_calibrated" if own_poses else "posed_calibrated")
    U.run_stream(model, images[:16], K, None if own_poses else T[:16])                  # the first call also compiles
    r = U.run_stream(model, images, K, None if own_poses else T)
    if own_poses:
        s, R, t = G.umeyama_sim3(T[:, :3, 3], r.T_wc[:, :3, 3])
        into = np.stack([G.apply_sim3_to_pose(s, R, t, x) for x in H])
    else:                                                                               # its world: camera 1, own unit
        into = np.linalg.inv(T[0]) @ H
        into[:, :3, 3] *= r.scale
    scene = U.prune(r.gaussians)
    out = U.render(scene, torch.tensor(into, dtype=torch.float32), torch.tensor(K, dtype=torch.float32))[0]
    save(race, "recosplat_own_poses" if own_poses else "recosplat", to_uint8(out), r.seconds, photos=len(images),
         gaussians=len(scene["means"]), peak_gb=round(r.peak_bytes / 1e9, 1))


def rememsplat(race: Path) -> None:
    import torch

    from perception.rememsplat import upstream as U
    d, hidden, _ = load(race)
    model = U.load_model(refiner=True)
    U.set_variant(model, "full")
    data = lambda n: U.prepare(model, d["rgb"][~hidden][:n], d["K"], d["T_wc"][~hidden][:n], d["depth"][~hidden][:n])
    U.run_stream(model, data(24))                                                       # the first call also compiles
    r = U.run_stream(model, data(None), keep_maps=False)
    K = torch.tensor(d["K"] / np.array([[BIG], [BIG], [1]]), dtype=torch.float32)
    out = U.render(model, r.maps[-1], torch.tensor(d["T_wc"][hidden], dtype=torch.float32), K, U.SIDE)
    save(race, "rememsplat", to_uint8(out), r.seconds, photos=int((~hidden).sum()), gaussians=r.map_sizes[-1], peak_gb=round(r.peak_gb, 1))


def tokengs(race: Path, steps: int = 50) -> None:
    """TokenGS++: 4,096 learned tokens for each group of 16 photos become the Gaussians."""
    import os

    import torch
    from safetensors.torch import load_file
    from tokengs.models.tokengs import TokenGS
    from tokengs.options import config_defaults
    from tokengs.stitching import prepare_stitching_scene, stitch_scene
    d, hidden, images = load(race)
    opt = config_defaults["stitch_tokengspp_8view"].evolve(                             # the settings of tokengs/stitch.py; our photos are square
        img_size=(BIG, BIG), evaluating=True, use_input_supervision=False, use_ttt_for_eval=False, rgb_loss_type="l1", lambda_rgb=0.8,
        lambda_ssim=0.2, lambda_lpips=0.0, lambda_mask=0.0, lambda_visibility=0.0, lambda_opacity=0.0, deferred_bp=False, mean_of_grads="none")
    torch.manual_seed(opt.seed)
    gpu = lambda x: torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32, device="cuda")
    K = d["K"]
    k = gpu(np.tile([K[0, 0], K[1, 1], K[0, 2], K[1, 2]], (len(d["rgb"]), 1)))
    model = TokenGS(opt).to("cuda").eval()
    model.load_state_dict(load_file(os.environ["TOKENGS_WEIGHTS"]), strict=True)
    scene = prepare_stitching_scene(images, gpu(d["T_wc"][~hidden]), k[:len(images)], gpu(d["depth"][~hidden][:, None]), opt)

    def build(n):
        torch.cuda.synchronize()
        t = time.time()
        with torch.autocast("cuda", torch.bfloat16):
            r = stitch_scene(model, scene, steps=n)
        torch.cuda.synchronize()
        return r, time.time() - t
    build(min(steps, 1))                                                                # the first call also compiles
    torch.cuda.reset_peak_memory_stats()
    r, seconds = build(steps)
    peak = torch.cuda.max_memory_allocated() / 1e9
    into = torch.linalg.inv(scene.anchor_to_world)[None] @ gpu(d["T_wc"][hidden])       # its world: the mean camera of the first 16 photos
    into[:, :3, 3] *= scene.anchor_scale
    out = model.gs.render(r.gaussians, torch.linalg.inv(into).transpose(1, 2)[None], torch.zeros(3), k[None, :len(into)])["images_pred"][0]
    save(race, "tokengs" if steps else "tokengs_raw", to_uint8(out), seconds, photos=len(images), gaussians=r.gaussians.shape[1],
         peak_gb=round(peak, 1), tuning_steps=steps)


def score(race: Path) -> list[dict]:
    import torch

    from integrations.anysplat import metrics as M
    d = np.load(race / "photos.npz")
    truth = np.stack([np.asarray(Image.fromarray(p).resize((SIDE, SIDE), Image.BOX)) for p in d["rgb"][::EVERY]]) / 255
    net, rows = M.Lpips("cuda"), []
    gpu = lambda x: torch.from_numpy(x.transpose(0, 3, 1, 2).copy()).float().cuda()
    for file in sorted(race.glob("*.json")):
        if file.stem == "race":
            continue
        out = np.load(file.with_suffix(".npz"))["drawings"] / 255
        psnr = [M.psnr(picture, photo) for picture, photo in zip(out, truth)]            # one number for each hidden photo
        rows.append({"method": file.stem, "psnr": float(np.mean(psnr)), "psnr_of_each_photo": [round(p, 2) for p in psnr],
                     "ssim": float(np.mean([M.ssim(a, b) for a, b in zip(out, truth)])),
                     "lpips": float(np.mean(net(gpu(out), gpu(truth)))), **json.loads(file.read_text())})
        print(rows[-1], flush=True)
    (race / "race.json").write_text(json.dumps({"hidden_photos": len(truth), "side": SIDE, "gpu": torch.cuda.get_device_name(0),
                                                "rows": sorted(rows, key=lambda r: -r["psnr"])}, indent=1) + "\n")
    return rows


if __name__ == "__main__":
    what, folders = sys.argv[1], [Path(p) for p in sys.argv[2:]]
    run = {"photos": photos, "gsplat": gsplat, "anysplat": anysplat, "recosplat": recosplat, "score": score,
           "recosplat_own_poses": lambda race: recosplat(race, own_poses=True), "rememsplat": rememsplat,
           "tokengs": tokengs, "tokengs_raw": lambda race: tokengs(race, steps=0),
           "splatfacto": splatfacto, "splatfacto_poses": lambda race: splatfacto(race, move_cameras=True)}
    start = time.time()
    run[what](*folders)
    print(f"{what}: {time.time() - start:.0f} s with loading")
