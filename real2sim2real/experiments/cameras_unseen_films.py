"""Compare three ways to find the cameras of a film: COLMAP alone, VGGT alone, and VGGT with a correction by COLMAP.

It measures the error against the true camera path, and the PSNR of a room that train_room.py trains with these cameras.
The 6 films come from TUM RGB-D. The paper of VGGT does not name this data set among its training data (arXiv 2503.11651,
section 3.4). A motion capture system measured the true path of the camera.

Get the films. Only the colour pictures and the true paths stay on the disk:

    mkdir films; cd films
    for f in 1_desk 1_plant 2_desk 2_dishes 3_long_office_household 3_teddy; do
        curl -L https://cvg.cit.tum.de/rgbd/dataset/freiburg${f%%_*}/rgbd_dataset_freiburg$f.tgz | tar -xz --wildcards '*/rgb/*' '*/groundtruth.txt'
    done

Run it from the top folder of the repository, with one GPU:

    pip install pycolmap==4.2.1 gsplat==1.5.3 opencv-python scipy safetensors einops huggingface_hub
    pip install --no-deps git+https://github.com/facebookresearch/vggt@a288dd0
    python -m real2sim2real.experiments.cameras_unseen_films films out                  # all films, one after the other
    python -m real2sim2real.experiments.cameras_unseen_films films out freiburg1_desk   # one film
    python -m real2sim2real.experiments.cameras_unseen_films films out again            # only the cameras, once more, on a free GPU
    python -m real2sim2real.experiments.cameras_unseen_films films out alone            # only the cameras, without help from the hidden photos
    python -m real2sim2real.experiments.cameras_unseen_films films out collect          # writes results/cameras_unseen_films.json

ROOMS_AT_ONCE=3 trains three rooms at the same time. The program train_room.py lies beside this file, or it comes from the Hugging Face Hub.
A fresh pass from scratch goes into the folder out/fresh. For other random numbers, change SEEDS. The step `collect` reads all these folders.

Films: J. Sturm et al., A Benchmark for the Evaluation of RGB-D SLAM Systems, IROS 2012, licence CC BY 4.0,
https://cvg.cit.tum.de/data/datasets/rgbd-dataset
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

RESULT = Path(__file__).resolve().parents[1] / "results/cameras_unseen_films.json"
FILMS = ("freiburg1_desk", "freiburg1_plant", "freiburg2_desk", "freiburg2_dishes", "freiburg3_long_office_household", "freiburg3_teddy")
LENS = {                                                       # published calibration: focal lengths, centre, and how the lens bends lines
    "freiburg1": ((517.3, 516.5, 318.6, 255.3), (0.2624, -0.9531, -0.0054, 0.0026, 1.1633)),
    "freiburg2": ((520.9, 521.0, 325.1, 249.7), (0.2312, -0.7849, -0.0033, -0.0001, 0.9172)),
    "freiburg3": ((535.4, 539.2, 320.1, 247.6), (0.0, 0.0, 0.0, 0.0, 0.0))}
BEGIN, END = 3, 21                                             # seconds after the first true pose
N, W, H = 64, 640, 480
COUNTS, SEEDS, METHODS = (56, 28, 14, 7), (0, 1), ("COLMAP", "VGGT", "VGGT + correction")
HIDDEN = list(range(4, N, 8))                                  # no room trains with these 8 photos, but they help to find the cameras
THREADS = min(24, os.cpu_count())
PROTOCOL = {
    "why": "The paper of VGGT names WildRGB in its list of training data (arXiv 2503.11651, section 3.4, page 6). The printed paper does not name TUM RGB-D. The list starts with the word 'including', so it can be incomplete.",
    "fixed": "We wrote down the rules before the first run. Three parts came later: repeat, alone and fresh.",
    "programs": "pycolmap 4.2.1 on the processor, PyTorch 2.9.1, gsplat 1.5.3, weights facebook/VGGT-1B.",
    "films": "Six films of TUM RGB-D (CC BY 4.0), chosen from their official descriptions. We use only the colour pictures and the true paths.",
    "clip": "All pictures from 3 to 21 seconds after the first pose of the true path.",
    "lens": "A real lens bends straight lines. So we redraw each picture as an ideal lens shows it, with the published calibration. The new picture has 640 x 480 pixels, one focal length, its centre in the middle and no empty corner. All methods get the same pictures, and no method knows the focal length.",
    "photos": "The clip is cut into 64 pieces, and the sharpest picture of each piece stays. Photos 4, 12, ... 60 are hidden: no room trains with them. The 56 others can teach the room: all of them, or 28, 14 or 7, spread evenly.",
    "helpers": "PSNR needs a camera for each hidden photo. So each method also gets the 8 hidden photos to find the cameras. It searches with 64, 36, 22 or 15 photos. The first spots of a room come from the same photos. This rule is the same for all methods.",
    "alone": "The cameras once more, without the 8 hidden photos. This is the case of a person who has only 56, 28, 14 or 7 photos. This part has no rooms. We added it after the first results.",
    "methods": "COLMAP: cameras from the photos alone. We only tell it that one simple lens took all photos (SIMPLE_PINHOLE), because the pictures are already redrawn for such a lens. All other settings are its own. VGGT: cameras of the network. VGGT + correction: these cameras, then points and bundle adjustment by COLMAP.",
    "seeds": "Two runs for each case. The seed goes to COLMAP and to the training of the room. VGGT draws no random numbers, so its cameras are the same in both runs.",
    "place": "Best turn, shift and size, then the root mean square distance from the true path. The path is the sum of the steps between the photos with a true pose. Only photos with a camera count.",
    "true_pose": "Interpolated between the true poses before and after the photo. If these are more than 0.1 seconds apart, the photo is not scored.",
    "direction": "Angle between the found and the true direction of the camera, after the same turn, as a root mean square. The value direction_own_turn_deg uses the turn that fits the directions best.",
    "psnr": "Mean over the 8 hidden photos, printed by train_room.py after 15,000 steps with 300,000 3D Gaussians. A room needs a camera for all 8 hidden photos and at least 50 sure spots. A spot is sure if 3 or more photos show it, with an error below 2 pixels.",
    "seconds": "Time to find the cameras, with the network already in memory. The main summary uses the seconds of the repeat. In the first pass and in the parts alone and fresh, other programs filled the GPU. So those seconds are too high.",
    "repeat": "The cameras of all runs once more, with the same seeds and on a GPU with little other work. COLMAP works with many threads, so the same seed can give another answer. All rooms of the main table come from the first pass.",
    "fresh": "All steps once more from scratch, with 56 and 14 photos and the seeds 0 and 2. With 14 photos, only seed 0 has rooms, so their PSNR stands in the rows and not in the summary. We added this part after the first results, because one film decided test A.",
    "summary": "First the average over the two runs of a film, then over the films. We compare COLMAP only on films in which it gave a camera to every photo in both runs.",
    "test_A": "With 56 photos, COLMAP and VGGT + correction are equally good. This holds if their mean PSNR differs by less than 0.5 dB.",
    "test_B": "With fewer photos, COLMAP leaves photos without a camera and VGGT does not. We count the runs.",
    "test_C": "The correction repairs VGGT. This holds if place error and PSNR are better in at least 5 of 6 films, with 56 photos.",
    "test_D": "With 7 photos, no method gives a good room. This holds if the mean PSNR of each method is below 20 dB."}


# ---------------------------------------------------------------- the film and its true path
def ideal_lens(film: str):
    """The widest ideal lens without empty corners, and where each of its pixels lies in the real picture."""
    (fx, fy, cx, cy), bend = LENS[film.split("_")[0]]
    for focal in range(400, 800):
        ideal = np.array([[focal, 0, (W - 1) / 2], [0, focal, (H - 1) / 2], [0, 0, 1.0]])
        u, v = cv2.initUndistortRectifyMap(np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]), np.array(bend), None, ideal, (W, H), cv2.CV_32FC1)
        if min(u.min(), v.min()) >= 0 and u.max() <= W - 1 and v.max() <= H - 1:
            return focal, u, v


def clip(data: Path, film: str, out: Path) -> dict:
    """64 sharp photos, and for each one the true place and direction of the camera."""
    source = data / f"rgbd_dataset_{film}"
    path = np.loadtxt(source / "groundtruth.txt")              # time, place x y z, turn as a quaternion x y z w
    path = path[np.unique(path[:, 0], return_index=True)[1]]
    files = sorted((source / "rgb").glob("*.png"), key=lambda p: float(p.stem))                # the name of a picture is its time
    files = [p for p in files if BEGIN <= float(p.stem) - path[0, 0] < END]
    focal, u, v = ideal_lens(film)
    best = {}
    for k, file in enumerate(files):
        picture = cv2.remap(cv2.imread(str(file)), u, v, cv2.INTER_CUBIC)
        sharp = cv2.Laplacian(cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
        piece = k * N // len(files)
        if sharp > best.get(piece, (0,))[0]: best[piece] = sharp, float(file.stem), picture
    (out / "photos").mkdir(parents=True)
    for i in range(N): cv2.imwrite(str(out / f"photos/{i:03d}.jpg"), best[i][2], [cv2.IMWRITE_JPEG_QUALITY, 95])

    clock = np.array([best[i][1] for i in range(N)])
    after = np.searchsorted(path[:, 0], clock).clip(1, len(path) - 1)
    truth = np.tile(np.eye(4), (N, 1, 1))                      # moves a point from the camera into the room
    truth[:, :3, 3] = np.array([np.interp(clock, path[:, 0], path[:, k]) for k in (1, 2, 3)]).T
    truth[:, :3, :3] = Slerp(path[:, 0], Rotation.from_quat(path[:, 4:]))(clock).as_matrix()
    known = path[after, 0] - path[after - 1, 0] <= 0.1
    steps = np.linalg.norm(np.diff(truth[known, :3, 3], axis=0), axis=1)
    np.savez(out / "truth.npz", truth=truth, known=known, clock=clock, focal=focal)
    return dict(truth=truth, known=known, focal=focal, path_m=float(steps.sum()), pictures=len(files))


def error(found, truth) -> dict:
    """Turn, shift and scale the found cameras onto the true path. Then measure what is left."""
    a, b = [x[:, :3, 3] - x[:, :3, 3].mean(0) for x in (found, truth)]
    u, d, v = np.linalg.svd(b.T @ a)
    flip = np.diag([1, 1, np.linalg.det(u @ v)])
    turn, size = u @ flip @ v, (d * flip.diagonal()).sum() / (a**2).sum()
    own = Rotation.from_matrix(truth[:, :3, :3] @ found[:, :3, :3].transpose(0, 2, 1)).mean().as_matrix()
    root = lambda x: float(np.sqrt(np.mean(np.square(x))))
    angle = lambda turn: root(np.degrees(Rotation.from_matrix(truth[:, :3, :3].transpose(0, 2, 1) @ turn @ found[:, :3, :3]).magnitude()))
    return dict(place_mm=1000 * root(np.linalg.norm(size * a @ turn.T - b, axis=1)), direction_deg=angle(turn), direction_own_turn_deg=angle(own))


# ---------------------------------------------------------------- the three methods
def load_network():
    import torch
    from vggt.models.vggt import VGGT
    net = VGGT.from_pretrained("facebook/VGGT-1B", enable_depth=False, enable_point=False, enable_track=False).cuda().eval()
    net.aggregator.half().cached_layer_indices = {23}
    with torch.no_grad(), torch.autocast("cuda", torch.float16): net(torch.zeros(2, 3, 392, 518, device="cuda"))     # the first call is slow
    return net


def ask_network(net, paths):
    """For each photo: how to move a point from the room into the camera. And one focal length in pixels."""
    import torch
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    x = load_and_preprocess_images([str(p) for p in paths]).cuda()
    with torch.no_grad(), torch.autocast("cuda", torch.float16): answer = net(x)["pose_enc"].float()
    guess, lens = [a[0].double().cpu().numpy() for a in pose_encoding_to_extri_intri(answer, x.shape[-2:])]
    return guess, float(np.median(lens[:, [0, 1], [0, 1]]) * W / x.shape[-1])


def find_spots(folder: Path, seed: int, focal=None) -> Path:
    """COLMAP finds small spots in each photo and looks for the same spots in every other photo."""
    import pycolmap
    file, check = folder / f"spots_{seed}_{'free' if focal is None else 'network'}.db", pycolmap.TwoViewGeometryOptions()
    file.unlink(missing_ok=True)
    lens = pycolmap.ImageReaderOptions(camera_model="SIMPLE_PINHOLE", camera_params="" if focal is None else f"{focal},{W / 2},{H / 2}")
    check.ransac.random_seed = seed
    pycolmap.extract_features(file, folder / "photos", camera_mode=pycolmap.CameraMode.SINGLE, reader_options=lens, extraction_options=pycolmap.FeatureExtractionOptions(num_threads=THREADS))
    pycolmap.match_exhaustive(file, matching_options=pycolmap.FeatureMatchingOptions(num_threads=THREADS), verification_options=check)
    return file


def settings(seed: int):
    import pycolmap
    options = pycolmap.IncrementalPipelineOptions(num_threads=THREADS, random_seed=seed)
    options.mapper.random_seed = options.triangulation.random_seed = seed
    return options


def colmap_alone(folder: Path, seed: int):
    import pycolmap
    file = find_spots(folder, seed)
    maps = pycolmap.incremental_mapping(file, folder / "photos", folder / "scene", options=settings(seed))
    return max(maps.values(), key=lambda m: m.num_reg_images()) if maps else None


def spots_of_network(folder: Path, seed: int, guess, focal):
    """The cameras stay where VGGT puts them. COLMAP only puts the spots into space."""
    import pycolmap
    file = find_spots(folder, seed, focal)
    with pycolmap.Database.open(file) as base: images, lenses = base.read_all_images(), base.read_all_cameras()
    scene = pycolmap.Reconstruction()
    scene.add_camera_with_trivial_rig(lenses[0])
    for image in images: scene.add_image_with_trivial_frame(image, pycolmap.Rigid3d(guess[int(image.name[:3])]))
    return pycolmap.triangulate_points(scene, file, folder / "photos", folder / "scene", options=settings(seed))


# ---------------------------------------------------------------- one film
def same_scale(cams, points):
    """Each method has its own unit of length, and train_room.py expects metres. So we choose a common one.
    The point at which all cameras look becomes the origin. The median camera is then 35 cm away from it."""
    across = [np.eye(3) - np.outer(d, d) for d in cams[:, :3, 2]]
    centre = np.linalg.solve(sum(across), sum(m @ c for m, c in zip(across, cams[:, :3, 3])))
    size, cams = 0.35 / np.median(np.linalg.norm(cams[:, :3, 3] - centre, axis=1)), cams.copy()
    cams[:, :3, 3] = (cams[:, :3, 3] - centre) * size
    return cams, (points - centre) * size


def keep(folder: Path, scene, photos, index, film: dict) -> dict:
    """Score the cameras, and write photos/ and cameras.npz for train_room.py. `index` gives the number of each photo in the film."""
    images = sorted((i for i in scene.images.values() if i.has_pose), key=lambda i: i.name) if scene else []
    if not images: return dict(placed=0)
    mine = np.array([index[int(i.name[:3])] for i in images])
    cams = np.linalg.inv([np.vstack([i.cam_from_world().matrix(), [0, 0, 0, 1]]) for i in images])
    scene.update_point_3d_errors()
    sure = [p for p in scene.points3D.values() if p.track.length() >= 3 and p.error < 2]
    row, scored = dict(placed=len(images), spots=len(sure), focal_px=round(images[0].camera.focal_length, 1)), film["known"][mine]
    if scored.sum() >= 4:
        row |= {k: round(x, 2) for k, x in error(cams[scored], film["truth"][mine[scored]]).items()}
        row |= dict(scored=int(scored.sum()), place_percent=round(row["place_mm"] / film["path_m"] / 10, 3))
    if len(images) >= 4 and len(sure) >= 50:
        (folder / "photos").mkdir(parents=True)
        for new, i in enumerate(mine): shutil.copy(photos[i], folder / f"photos/{new:03d}.jpg")
        places, points = same_scale(cams, np.array([p.xyz for p in sure]))
        np.savez(folder / "cameras.npz", K=images[0].camera.calibration_matrix(), cams=places, spots=points, colours=np.array([p.color for p in sure]),
                 hidden=[new for new, i in enumerate(mine) if i in HIDDEN], index=mine)
    return row


def timed(job):
    """The result of a job, its seconds, and the text of its error."""
    start = time.time()
    try: return job(), time.time() - start, None
    except Exception as problem: return None, time.time() - start, repr(problem)[:300]


def cameras(out: Path, name: str, film: dict, net, helpers=HIDDEN) -> list[dict]:
    """The answers of the three methods for 56, 28, 14 and 7 photos. The helpers are more photos for the search."""
    import pycolmap
    photos, rest, rows = sorted((out / "photos").glob("*.jpg")), [i for i in range(N) if i not in HIDDEN], []

    def note(method, scene, seconds, problem):
        row = dict(film=name, photos=count, method=method, seed=seed, placed=0, of=len(index), seconds=round(seconds, 1))
        rows.append(row | (dict(failed=problem) if problem else keep(out / f"{count}_{method.replace(' ', '')}_{seed}", scene, photos, index, film)))
        print(json.dumps(rows[-1]), flush=True)

    for count in COUNTS:
        index = sorted([*helpers, *(rest[int(i)] for i in np.linspace(0, len(rest) - 1, count).round())])
        work = out / f"work_{count}"
        for part in ("photos", "scene"): (work / part).mkdir(parents=True)
        for i, k in enumerate(index): shutil.copy(photos[k], work / f"photos/{i:03d}.jpg")
        (guess, focal), network_s, _ = timed(lambda: ask_network(net, sorted((work / "photos").glob("*.jpg"))))
        for seed in SEEDS:
            note("COLMAP", *timed(lambda: colmap_alone(work, seed)))
            scene, spots_s, problem = timed(lambda: spots_of_network(work, seed, guess, focal))
            note("VGGT", scene, network_s, problem)            # nobody needs the spots to know these cameras, only to begin the room
            if scene: _, correct_s, problem = timed(lambda: pycolmap.bundle_adjustment(scene))
            note("VGGT + correction", scene, network_s + spots_s + (correct_s if scene else 0), problem)
    return rows


def psnr_of(folder: Path):
    """The last number that train_room.py printed, or None."""
    log = folder / "train.log"
    found = re.findall(r"step 15000: .* hidden photos ([\d.]+) dB", log.read_text()) if log.exists() else []
    return float(found[-1]) if found else None


def rooms(out: Path) -> None:
    """Train a room with each answer that has a camera for all 8 hidden photos. First seed 0, and there 56 photos before 28, 14 and 7."""
    program, line = out / "train_room.py", "hidden = list(range(4, len(photos), 8))"
    if not program.exists():
        from huggingface_hub import hf_hub_download
        beside = Path(__file__).with_name("train_room.py")
        text = (beside if beside.exists() else Path(hf_hub_download("anatolicvs/film-to-robot", "programs/train_room.py"))).read_text()
        assert text.count(line) == 1
        program.write_text(text.replace(line, 'hidden = data["hidden"].tolist()'))               # COLMAP can leave photos out, so the numbers change

    def train(folder):
        with open(folder / "train.log", "w") as log:
            subprocess.run([sys.executable, program, folder, folder / "room.safetensors", "300000", folder.name[-1]], stdout=log, stderr=log)
        print(folder.parent.name, folder.name, psnr_of(folder), flush=True)

    todo = sorted((f.parent for f in out.glob("*/*/cameras.npz")), key=lambda f: (f.name[-1], -int(f.name.split("_")[0]), f))
    todo = [f for f in todo if psnr_of(f) is None and len(np.load(f / "cameras.npz")["hidden"]) == len(HIDDEN)]
    with ThreadPoolExecutor(int(os.environ.get("ROOMS_AT_ONCE", 1))) as crew: list(crew.map(train, todo))


# ---------------------------------------------------------------- all films together
def summary(rows: list[dict]) -> dict:
    """One line for each number of photos and method. And one line for each comparison of our way with another method."""
    def value(film, count, method, key):                       # the average of the two runs, if both have this number
        two = [r.get(key) for r in rows if (r["film"], r["photos"], r["method"]) == (film, count, method)]
        return None if None in two or not two else float(np.mean(two))

    def over_films(films, count, method):                      # errors: the middle film and the worst film. PSNR: the average
        place, mm, direction, psnr = [[x for f in films if (x := value(f, count, method, key)) is not None] for key in ("place_percent", "place_mm", "direction_deg", "psnr")]
        line = dict(films=len(films), rooms=len(psnr))
        if place: line |= dict(place_percent_median=np.median(place), place_percent_worst=max(place), place_mm_median=np.median(mm), direction_deg_median=np.median(direction))
        if psnr: line |= dict(psnr_mean=np.mean(psnr))
        return {key: round(float(x), 2) if isinstance(x, float) else x for key, x in line.items()}

    table, duels, ours = [], [], "VGGT + correction"
    for count in sorted({r["photos"] for r in rows}, reverse=True):
        whole = [f for f in FILMS if all(r["placed"] == r["of"] for r in rows if (r["film"], r["photos"], r["method"]) == (f, count, "COLMAP"))]
        for method in METHODS:
            runs = [r for r in rows if (r["photos"], r["method"]) == (count, method)]
            table.append(dict(photos=count, photos_for_the_search=runs[0]["of"], method=method, runs=len(runs), runs_with_all_cameras=sum(r["placed"] == r["of"] for r in runs),
                              photos_with_camera_percent=round(100 * sum(r["placed"] for r in runs) / sum(r["of"] for r in runs), 1),
                              seconds_median=round(float(np.median([r.get("repeat", r)["seconds"] for r in runs])), 1), films_that_colmap_finished=over_films(whole, count, method),
                              **({} if method == "COLMAP" else dict(all_films=over_films(FILMS, count, method)))))
        for other, films in (("VGGT", FILMS), ("COLMAP", whole)):
            error, psnr = [[(value(f, count, ours, key), value(f, count, other, key)) for f in films] for key in ("place_mm", "psnr")]
            psnr = [(x, y) for x, y in psnr if x and y]
            duels.append(dict(photos=count, ours=ours, other=other, films=len(films), ours_has_smaller_place_error=sum(x < y for x, y in error), rooms=len(psnr),
                              ours_has_higher_psnr=sum(x > y for x, y in psnr), psnr_gain_db_mean=round(float(np.mean([x - y for x, y in psnr])), 2) if psnr else None))
    return dict(summary=table, duels=duels)


def collect(out: Path) -> None:
    def load(folder):                                          # all rows of one pass
        return [r for f in FILMS if (folder / f / "film.json").exists() for r in json.loads((folder / f / "film.json").read_text())["rows"]]

    def add_psnr(rows, folder):
        for r in rows:
            psnr = psnr_of(folder / r["film"] / f"{r['photos']}_{r['method'].replace(' ', '')}_{r['seed']}")
            if psnr: r["psnr"] = psnr
        return rows

    films = {f: {k: x for k, x in json.loads((out / f / "film.json").read_text()).items() if k != "rows"} for f in FILMS if (out / f / "film.json").exists()}
    who = lambda r: (r["film"], r["photos"], r["method"], r["seed"])
    rows, twins = load(out), {who(r): r for r in load(out / "again")}
    for r in rows:
        if who(r) in twins: r["repeat"] = {k: x for k, x in twins[who(r)].items() if k in ("placed", "place_mm", "direction_deg", "seconds")}
    all_parts = dict(protocol=PROTOCOL, films=films, **summary(add_psnr(rows, out)), rows=rows)
    for name in ("alone", "fresh"):
        more = add_psnr(load(out / name), out / name)
        if more: all_parts[name] = dict(**summary(more), rows=more)
    RESULT.write_text(json.dumps(all_parts, indent=1) + "\n")
    print(f"{len(rows)} runs of {len(films)} films, {sum('psnr' in r for r in rows)} rooms")


def main() -> None:
    data, out, names = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), sys.argv[3:]
    if names == ["collect"]: return collect(out)
    part = names[0] if names in (["again"], ["alone"]) else None                                # these two have no rooms
    if part: out, names = out / part, []
    todo = [name for name in names or FILMS if not (out / name / "film.json").exists()]          # a second start goes on from here
    net = load_network() if todo else None
    for name in todo:
        start, folder = time.time(), out / name
        shutil.rmtree(folder, ignore_errors=True)
        film = clip(data, name, folder)
        rows = cameras(folder, name, film, net, [] if part == "alone" else HIDDEN)
        about = dict(pictures=film["pictures"], path_m=round(film["path_m"], 3), scored_photos=int(film["known"].sum()), true_focal_px=film["focal"])
        (folder / "film.json").write_text(json.dumps(dict(about, rows=rows), indent=1))
        print(f"{name}: all cameras after {time.time() - start:.0f} s", flush=True)
    if part: return
    if net:
        del net                                                # free the memory of the GPU for the rooms
        import torch
        torch.cuda.empty_cache()
    rooms(out)


if __name__ == "__main__":
    main()
