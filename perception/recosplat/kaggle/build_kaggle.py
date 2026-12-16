"""Build the Kaggle notebook of the ReCoSplat lesson, and stage the kernel folder for Kaggle.

    python perception/recosplat/kaggle/build_kaggle.py                    # write notebooks/ (notebook, metadata)
    python perception/recosplat/kaggle/build_kaggle.py --check            # exit 1 when notebooks/ is old
    python perception/recosplat/kaggle/build_kaggle.py --markdown FILE    # the text cells, for the STE linter
    python perception/recosplat/kaggle/build_kaggle.py --stage DIR        # DIR/kernel: notebook and metadata
    python perception/recosplat/kaggle/build_kaggle.py --collect DIR ...  # proof/proof.json from executed notebooks

Run it from the repository root with Python 3.11 or newer. The notebook carries files of this repository (Apache-2.0)
in one hidden cell. It carries no ReCoSplat code: that repository states no license, so the notebook clones it at the
pinned commit while it runs. The weights come from the Hugging Face Hub at a pinned revision while it runs; their model
card carries the tag "license: mit". No weight file is uploaded to Kaggle.
The repository values in the comparison table come from perception/recosplat/results/ at build time.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))

from perception.recosplat import fetch  # noqa: E402

NOTEBOOKS = HERE / "notebooks"
PROOF = HERE / "proof/proof.json"
KAGGLE_USER = "aytacozkan"
SLUG = "recosplat-online-gaussian-splatting"
TITLE = "ReCoSplat Online Gaussian Splatting"
SOURCE_FOLDER = "lesson_src"
UPSTREAM = {"url": "https://github.com/peelstnac/ReCoSplat.git", "commit": "2aed81e3c4a591b487eb2a8630df12124521e229"}
PINS = {
    "uv": "0.13.7", "python": "3.10.18", "upstream": UPSTREAM,
    "weights": {"repo": fetch.WEIGHTS_REPO, "commit": fetch.WEIGHTS_COMMIT, "file": fetch.WEIGHTS_FILE,
                "sha256": fetch.WEIGHTS_SHA256},
    # torch 2.4.1, not the 2.5.1 of the lesson: for this version gsplat 1.5.3 has a wheel with compiled CUDA code.
    "packages": ["torch==2.4.1+cu124", "torchvision==0.19.1+cu124", "gsplat==1.5.3+pt24cu124", "numpy==1.26.4",
                 "scipy==1.13.1", "omegaconf==2.3.0", "dacite==1.9.2", "einops==0.8.1", "jaxtyping==0.3.3",
                 "pillow==10.4.0", "scikit-image==0.25.2", "safetensors==0.5.3", "setuptools==75.6.0",
                 "mujoco==3.3.7", "matplotlib==3.9.4"],
    "indexes": ["https://download.pytorch.org/whl/cu124", "https://docs.gsplat.studio/whl/pt24cu124"],
}
CARRIED = (
    "integrations/anysplat/geometry.py",
    "integrations/anysplat/metrics.py",
    "perception/recosplat/kv_cache.py",
    "perception/recosplat/pose_gap.py",
    "perception/recosplat/refine.py",
    "perception/recosplat/views.py",
    "perception/recosplat/upstream.py",
    "perception/recosplat/experiment.py",
    "perception/recosplat/probe.py",
    "perception/recosplat/room.py",
    "perception/recosplat/kaggle/run_small.py",
    "perception/recosplat/kaggle/demo.py",
)
FILE_MARK = "# ==== file: "  # one line of this form starts each file in the hidden cell of the lesson files
RESULTS = REPO / "perception/recosplat/results"

INTRO = r"""
# ReCoSplat: watch a 3D scene grow from a moving camera

Picture a robot that rolls through a room with one camera. Every few frames it would like a fresh 3D model of what it has seen so far, one that it can look at from any angle, and it cannot stop for minutes to optimize that model. ReCoSplat, a 3DV 2027 paper by Freeman Cheng and colleagues, is built for exactly this situation. It reads the video in small chunks of eight pictures. After each chunk it hands back a complete scene made of 3D Gaussians, together with a camera pose, a focal length and a depth map for every picture. It never looks ahead, so the scene is ready while the camera is still moving.

Two ideas carry the method. The first is a compact memory: instead of keeping every old picture, the network keeps a small key/value cache of the past. The second gives the method its name, *render and compare*. Before the model places new Gaussians, it renders the scene it already has from the new camera and lets the network compare that render with the real picture.

In this notebook we run the published model end to end on a small room built in the MuJoCo simulator. The simulator knows every true camera pose and every true depth value, so we can check each answer against the truth instead of judging it by eye. We will look at the input, run the model in a few lines, fly around the scene it builds, and then measure how good it is and how that compares with the paper.

| | |
|---|---|
| Paper | Cheng et al., "ReCoSplat: Online Feed-Forward Gaussian Splatting via Render-and-Compare", 3DV 2027, [arXiv 2603.09968](https://arxiv.org/abs/2603.09968) |
| Code | [peelstnac/ReCoSplat](https://github.com/peelstnac/ReCoSplat), fetched at commit `__COMMIT__` while the notebook runs |
| Weights | [chfrn/ReCoSplat](https://huggingface.co/chfrn/ReCoSplat) on the Hugging Face Hub, revision `__WEIGHTS__`, 4.49 GB, downloaded while the notebook runs; MIT license tag of the model card |
| Hardware | One T4 GPU is enough. Turn on the internet in the notebook settings. |
"""

SETUP_TEXT = r"""
## Setting up

The next five cells are folded away because they are plumbing, not part of the story. They build a separate Python environment with PyTorch 2.4 and the `gsplat` rasterizer, fetch the ReCoSplat code at a fixed commit, download the published weights from the Hugging Face Hub and check their SHA-256, and write the small helper modules of this tutorial. You can unfold them at any time, but you do not need them to follow along: the lines they print tell you what happened. The appendix lists how long each part took in our test runs.

Why a separate environment? `gsplat` contains CUDA code, and its project publishes a compiled package for Python 3.10 with PyTorch 2.4 and CUDA 12.4. Using exactly those versions means no compiler is needed on Kaggle.
"""

SETUP = r'''
import base64
import hashlib
import json
import os
import pathlib
import platform
import shutil
import subprocess
import sys
import time

from IPython.core.magic import register_cell_magic
from IPython.display import HTML, Image, Markdown, display

T0 = time.time()
TIMES = {}
ON_KAGGLE = pathlib.Path("/kaggle/working").is_dir()
WORK = pathlib.Path(os.environ.get("RECO_NB_WORK") or ("/tmp/recosplat" if ON_KAGGLE else "recosplat_work")).resolve()
OUT = pathlib.Path(os.environ.get("RECO_NB_OUT") or "recosplat_out").resolve()
SRC = pathlib.Path("__SOURCE__").resolve()          # the helper modules of the tutorial go here
PINS = __PINS__
for folder in (WORK, OUT, SRC):
    folder.mkdir(parents=True, exist_ok=True)
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                     capture_output=True, text=True).stdout.strip()
print(f"Python {platform.python_version()}, GPU: {gpu or 'none'}, {shutil.disk_usage(WORK).free / 1e9:.0f} GB free")
if not gpu:
    raise RuntimeError("This notebook needs a GPU. Select the accelerator GPU T4 in the settings.")

ENV = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV", "PYTHONHOME", "MPLBACKEND")}
ENV.update(PYTHONNOUSERSITE="1", UV_PYTHON_INSTALL_DIR=str(WORK / "uv_python"), UV_NO_PROGRESS="1", NO_COLOR="1",
           UV_CACHE_DIR=os.environ.get("UV_CACHE_DIR") or str(WORK / "uv_cache"), UV_LINK_MODE="copy")


def run(args, env=None, cwd=None, live=False):
    """Run one command. With live=True its output appears line by line. Raises when the command fails."""
    p = subprocess.Popen([str(a) for a in args], env=env or ENV, cwd=cwd, text=True, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT)
    lines = []
    for line in p.stdout:
        lines.append(line)
        if live:
            print(line, end="", flush=True)
    if p.wait() != 0:
        print("".join(lines[-40:]))
        raise RuntimeError(f"exit status {p.returncode}: {args[0]}")
    return "".join(lines)


@register_cell_magic
def lesson_files(line, cell):
    """Write each file of the cell (a line FILE_MARK + path starts each one) below SRC, unchanged."""
    parts = ("\n" + cell).split("\n__MARK__")
    for part in parts[1:]:
        path, body = part.split("\n", 1)
        (SRC / path).parent.mkdir(parents=True, exist_ok=True)
        (SRC / path).write_text(body.rstrip("\n") + "\n")
    print(f"{len(parts) - 1} helper modules written to {SRC.name}/")


t = time.time()
UV = WORK / "uv" / "bin" / "uv"
PY = WORK / "venv" / "bin" / "python"
if not UV.exists():
    run([sys.executable, "-m", "pip", "install", "-q", "--no-warn-script-location", "--target", WORK / "uv", f"uv=={PINS['uv']}"],
        env=dict(ENV, PIP_DISABLE_PIP_VERSION_CHECK="1"))
if not PY.exists():
    run([UV, "venv", "-q", "--managed-python", "--python", PINS["python"], WORK / "venv"])
indexes = [x for url in PINS["indexes"] for x in ("--extra-index-url", url)]
run([UV, "pip", "install", "-q", "--python", PY, "--index-strategy", "unsafe-best-match", *indexes, *PINS["packages"]])
TIMES["install_s"] = round(time.time() - t)
print(run([PY, "-c", "import torch, gsplat; print('environment ready: torch', torch.__version__, 'gsplat', "
                     "gsplat.__version__, 'compute capability', torch.cuda.get_device_capability(0))"]).strip())
'''

CLONE = r'''
t = time.time()
UP = WORK / "ReCoSplat"
if not (UP / ".git").is_dir():
    run(["git", "init", "-q", UP])
    run(["git", "-C", UP, "remote", "add", "origin", PINS["upstream"]["url"]])
run(["git", "-C", UP, "fetch", "-q", "--depth", "1", "origin", PINS["upstream"]["commit"]])
run(["git", "-C", UP, "checkout", "-q", "FETCH_HEAD"])
print(f"ReCoSplat code at commit {PINS['upstream']['commit'][:7]}")

spec = PINS["weights"]
WEIGHTS = WORK / spec["file"]
if not WEIGHTS.exists():
    run(["curl", "-sSL", "--retry", "3", "-o", WEIGHTS,
         f"https://huggingface.co/{spec['repo']}/resolve/{spec['commit']}/{spec['file']}"])
digest = hashlib.sha256()
with open(WEIGHTS, "rb") as f:
    while block := f.read(1 << 24):
        digest.update(block)
if digest.hexdigest() != spec["sha256"]:
    raise RuntimeError(f"wrong SHA-256 of {WEIGHTS.name}: {digest.hexdigest()}")
source = "Hugging Face"
TIMES["weights_s"] = round(time.time() - t)
print(f"{WEIGHTS.name}: {WEIGHTS.stat().st_size / 1e9:.2f} GB from {source}, SHA-256 equal to the published file")
'''

TOOLS = r'''
LESSON_ENV = dict(ENV, PYTHONPATH=str(SRC), RECOSPLAT_SRC=str(UP), RECOSPLAT_WEIGHTS=str(WEIGHTS), RECOSPLAT_ROOT=str(WORK),
                  RECO_DEMO_OUT=str(OUT), PYTHONDONTWRITEBYTECODE="1", TORCH_HOME=str(WORK / "torch_home"))
PRELUDE = """import os, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
OUT = Path(os.environ["RECO_DEMO_OUT"])
SCENE, RESULTS = OUT / "room_s0.npz", OUT / "results.json"
if os.environ.get("RECO_NB_MEMORY_GB"):  # local test only: the GPU memory of a T4
    import torch
    torch.cuda.set_per_process_memory_fraction(float(os.environ["RECO_NB_MEMORY_GB"]) * 1e9 / torch.cuda.get_device_properties(0).total_memory)
"""


def show(name):
    """Show a picture of the output folder: PNG inline, GIF as an animation."""
    path = OUT / name
    if path.suffix == ".gif":
        display(HTML(f'<img src="data:image/gif;base64,{base64.b64encode(path.read_bytes()).decode()}" style="max-width:100%">'))
    else:
        display(Image(filename=str(path)))


CELL_SECONDS = []


@register_cell_magic
def recosplat(line, cell):
    """Run the cell in the ReCoSplat environment. A printed line "@@show FILE" becomes a picture."""
    t = time.time()
    script = WORK / "cell.py"
    script.write_text(PRELUDE + cell)
    p = subprocess.Popen([str(PY), str(script)], env=LESSON_ENV, cwd=WORK, text=True, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT)
    lines = []
    for out_line in p.stdout:
        lines.append(out_line)
        if out_line.startswith("@@show "):
            show(pathlib.Path(out_line[7:].strip()).name)
        else:
            print(out_line, end="", flush=True)
    if p.wait() != 0:
        raise RuntimeError("the cell failed in the ReCoSplat environment:\n" + "".join(lines[-30:]))
    CELL_SECONDS.append(round(time.time() - t))


# MuJoCo draws the room with EGL on the GPU. Without EGL, it falls back to the CPU renderer OSMesa.
for backend in ("egl", "osmesa"):
    LESSON_ENV.update(MUJOCO_GL=backend, PYOPENGL_PLATFORM=backend)
    try:
        run([PY, "-c", "import mujoco; r = mujoco.Renderer(mujoco.MjModel.from_xml_string('<mujoco/>'), 8, 8); r.close()"],
            env=LESSON_ENV)
        break
    except RuntimeError:
        if backend == "osmesa":
            raise
        if os.geteuid() == 0 and shutil.which("apt-get"):
            subprocess.run("apt-get -qq update && apt-get -qq install -y libosmesa6", shell=True, check=False)
print(f"MuJoCo renders with {backend}; cells that start with %%recosplat run in the new environment")
'''

SCENE_TEXT = r"""
## 1. The room and the camera

Our test scene is a small room, eight metres on each side, with textured walls, a textured floor and seven objects near the middle. A camera walks three quarters of the way around the room, slightly up and down, always looking at the centre, and takes 80 pictures. We keep every fifth picture out of the stream. The model never sees these 16 pictures, which makes them a fair test later: if the scene is right, a render from their camera should look just like them.

The next cell renders the room with MuJoCo and shows a few of the frames next to the camera path. Like every cell that starts with `%%recosplat`, it runs in the environment from the setup. `SCENE` is the file that holds the 80 pictures with their true poses, focal length and depth.
"""

SCENE = r'''
%%recosplat
from perception.recosplat import room
from perception.recosplat.kaggle import demo

print(room.write((OUT, 0, 80)))   # room number 0: pictures, true poses, focal length and depth
demo.show_scene(SCENE)
'''

SCENE_AFTER = r"""
On the left are six of the pictures that the model will read, in the order of the walk. The textures have the statistics of natural photographs, so every patch of wall looks a little different and the camera can tell where it is. On the right is the room from above. The blue dots are the 64 cameras of the stream with short arrows for their viewing direction, and the orange crosses are the 16 held-back pictures, which sit between the stream cameras. Notice the open quarter of the circle: nothing was filmed from that side, which will matter when we fly around the finished scene.
"""

MODEL_TEXT = r"""
## 2. The model in a few lines

Here is the whole method from the user's side. We load the published weights, choose an input mode, hand the 64 pictures to `run_stream`, and get back the Gaussians together with a pose, a focal length and a depth map for every picture.

ReCoSplat has three input modes: you can give it the camera poses and the focal length, only the focal length, or nothing at all. We use the middle one, `unposed_calibrated`. We tell the model the focal length of the camera but not where the camera was, so it has to find every pose on its own. That is the realistic case for a robot with a calibrated camera and no reliable odometry. The last line of the cell renders the pictures that the next section shows.
"""

MODEL_CELL = r'''
%%recosplat
from perception.recosplat import upstream as U, views as V
from perception.recosplat.kaggle import demo

encoder = U.load_model("cuda")                   # the published weights, 1.1 billion numbers
views = V.load_views(SCENE)                      # 80 pictures of 224 x 224 pixels with the true cameras
stream, hidden = V.split(len(views.rgb))         # 64 pictures for the model, 16 held back
U.set_mode(encoder, "unposed_calibrated")        # we give the focal length, the model finds the poses
result = U.run_stream(encoder, V.to_tensor(views.rgb[stream], "cuda"), views.K)
scene = U.prune(result.gaussians)                # keep the Gaussians that are not almost transparent

print(f"{len(stream)} pictures in {len(result.chunk_views)} chunks, {result.seconds:.1f} s in total")
print(f"{len(scene['means']):,} visible Gaussians, {result.peak_bytes / 1e9:.1f} GB of GPU memory at the peak")
demo.show_stream(views, stream, hidden, result, scene)   # pictures for section 3
'''

MODEL_AFTER = r"""
That is the complete scene. There was no training on this room and no optimization: each chunk went through the network once. The first chunk holds eight pictures and every later chunk eight more, and the time includes the first call of the GPU kernels, so a running system would be a little faster. Each picture contributes one Gaussian per pixel, and `prune` drops the ones that are almost transparent, below the opacity at which the renderer skips them; the count above is what remains.

You may wonder why there is no training run in this notebook. The authors trained ReCoSplat on eight GPUs with 48 GB each, on DL3DV-10K and ScanNet++, and both data sets are released only to people who accept their terms. What fits a T4 is the finished model, so that is what we run, and section 4 checks it against the truth.
"""

HELD_TEXT = r"""
## 3. What the model built

### 3.1 Pictures it never saw

The fairest test of a 3D scene is a view from a camera that was not in the input. For each held-back picture we take its true camera and render the Gaussians from there. One detail: the model chose its own origin and its own unit of length, so we first estimate a single similarity transform from the 64 stream cameras and use it to move the true camera into the model's coordinates. Nothing else is fitted.
"""

HELD = r'''
show("held_out.png")
'''

HELD_AFTER = r"""
The top row shows four of the held-back pictures, the bottom row the renders from the same cameras, with the peak signal-to-noise ratio (PSNR) of each pair. The objects sit where they should and keep their shapes and textures. Look at the edges of the frames and at surfaces that only a few stream cameras saw at a grazing angle: that is where the render turns soft first.
"""

TURN_TEXT = r"""
### 3.2 A flight around the room

Now let us leave the path of the camera altogether. The animation flies once around the room, 60 cm higher than the input camera and a little closer to the centre. On the left is the true room from MuJoCo, on the right the Gaussians of ReCoSplat seen from the same camera.
"""

TURN = r'''
show("turntable.gif")
'''

TURN_AFTER = r"""
For most of the turn the two halves move together: the objects keep their place and their size, which is what a consistent 3D scene means. Watch the last quarter of the flight. From there the camera looks at a stretch of wall that no input picture showed, so the render has dark gaps where that wall should be, and the floor near it turns blurry. Feed-forward reconstruction does not invent what it never saw.
"""

DEPTH_TEXT = r"""
### 3.3 Depth

Besides the Gaussians, the model returns a depth map for every input picture. MuJoCo gives the exact depth, so we can compare them pixel by pixel. A depth from a single moving camera is only known up to scale, so each map gets the one scale factor that fits it best before we measure the error.
"""

DEPTH = r'''
show("depth.png")
'''

DEPTH_AFTER = r"""
The rows show the picture, the true depth and the depth of ReCoSplat on the same colour scale. The layout is right: the floor, the walls and every object sit at the right distance. Look closer and you can see the patch grid of the network. The outlines of the objects come out as small steps, a faint grid pattern covers the map, and a few blocks at the edges of the frame fall far off. The number above each ReCoSplat map is its mean relative difference to the true depth.
"""

PATH_TEXT = r"""
### 3.4 The camera path

Finally, the poses. The model estimated where each of the 64 cameras stood. We move its path into the room with one similarity transform and draw it over the true path.
"""

PATH = r'''
show("path.png")
'''

PATH_AFTER = r"""
The dots of the estimated path lie on the true one. The title gives the mean rotation error of the cameras and the root mean square of their position error after the alignment. Errors of this size matter: with this camera, a turn of one degree already shifts the picture by about three pixels.
"""

MEASURE_TEXT = r"""
## 4. How good is it, in numbers

Pictures are convincing, but numbers can be compared. The next cell repeats the run for streams of 8, 16, 32 and 64 pictures, in all three input modes, and scores the 16 held-back pictures in two ways. In the first, each held-back camera stands at its true pose, moved into the model's coordinates as before; that is the situation of a robot that knows where its camera is. In the second, each held-back camera then takes 100 small gradient steps until its render fits the picture best. The paper scores the modes without given poses in this second way, so that is the number to compare with the paper. With given poses there is nothing to refine, and those streams keep the first score in both panels.

The same cell also measures the memory of the model and probes its render-and-compare step; sections 5 and 6 show those results. This is the longest cell of the notebook.
"""

MEASURE = r'''
%%recosplat
from perception.recosplat.kaggle import demo, run_small

results = run_small.measure(SCENE, OUT)          # 4 stream lengths x 3 input modes, then the cache and the probe
demo.show_quality(results)
demo.show_cache(results, announce=False)         # for section 5
demo.show_probe(results, announce=False)         # for section 6
'''

MEASURE_AFTER = r"""
Each point is the mean PSNR of the 16 held-back pictures; the bars are the 95 % interval of that mean over the pictures. With given poses, more pictures steadily improve the scene. When the model has to find the poses itself, the score at the true pose stays lower and no longer rises with the length of the stream: small pose errors put the new Gaussians slightly off, and a camera at the true pose sees that. After refinement, most of the gap closes, because the refinement absorbs part of the pose error. Letting the model also guess the focal length costs the most.

How do these numbers compare with the repository and the paper? The table puts them side by side.
"""

COMPARE = r'''
compare_table()
'''

COMPARE_AFTER = r"""
Three things are worth noticing. First, room 0 is also one of the 16 rooms of the repository experiment, but the pictures are not quite the same. This notebook renders the room with MuJoCo 3.3.7, a release that installs on Python 3.10, and the repository renders it with MuJoCo 4.0.1. The two releases draw the same geometry with slightly different colours. With given poses that hardly matters, and the two room 0 columns agree. Without given poses the model reads slightly different pictures, finds slightly different camera poses, and the scores that depend on those poses move by up to a few decibels. That is a lesson in itself: the camera head reacts to small changes of its input. The software is not the cause: we ran both software stacks on the same pictures, and they gave the same numbers. The attention kernel matters little as well. The repository also ran all 16 rooms with float32 attention, and with own poses and given K the PSNR at the true pose changed by __F32_CAL__ dB.

Second, the paper's numbers come from real estate videos, a different and harder kind of scene, so the absolute decibels do not carry over; the order of the modes does. Third, the repository reproduces the paper's RealEstate10K rows with the unchanged upstream evaluation, which is the real check that the released weights behave as published.
"""

CACHE_TEXT = r"""
## 5. The memory of the past

When a new chunk arrives, its pictures attend to the old ones. A transformer layer needs a key and a value vector for every old token to do this, so it keeps them in a cache. One picture has 256 image tokens and 5 extra tokens, and one layer stores 2 x 261 x 1024 numbers of two bytes for it, about 1.07 MB. Over 18 global layers and hundreds of pictures this adds up quickly.

ReCoSplat cuts the cache in two ways. The first 10 of the 18 global layers keep nothing and look only at the current chunk. The remaining 8 layers keep all pictures of the first chunk but only the last picture of every later chunk. The plot compares the bytes that the running model actually holds with a count from the formula, with and without this compression.
"""

CACHE = r'''
show("cache.png")
'''

CACHE_AFTER = r"""
The circles are the bytes in the model's memory and the lines are the count; they agree exactly, so the formula explains the whole cache. Without compression the cache grows linearly with every picture. With the released compression it grows much more slowly, because each new chunk adds only one picture in only 8 layers. The right panel shows the effect on speed: with the compression each chunk attends to a smaller past, so the speed falls more slowly as the stream grows. At 64 pictures the gap is still small; the repository measures streams of up to 600 pictures, where the last chunk runs about twice as fast with the compression.
"""

PROBE_TEXT = r"""
## 6. Render and compare under a wrong pose

During training, the model always placed new Gaussians with the true camera poses. At test time the poses come from the model itself, so they can be wrong. Render and compare is meant to make such an error visible: the model renders its old scene from the assumed pose and shows that render, next to the real picture, to the heads that predict the new Gaussians. A wrong pose then shows up as a shift between the two images.

To see what the network does with this signal, we run a stream of 32 pictures with given poses and turn the last 8 cameras on purpose by 1, 2 and 4 degrees. We measure two answers: how much of the turn the new points undo by moving back, and how many new points stay visible. As a control, we repeat the run with the render hidden from the network.
"""

PROBE = r'''
show("probe.png")
'''

PROBE_AFTER = r"""
The left panel shows that the new points hardly move back: they undo only a few percent of the turn, if anything. The right panel shows what the network does instead. As the turn grows, fewer new points stay visible; the heads make the points that do not fit transparent. With the render hidden, nothing changes at all, which confirms that the render is the only path from the pose to the new points. So render and compare keeps a wrong pose from smearing the scene, but it does not repair the pose. That fits the training, which never showed the network a wrong pose.
"""

CLOSING_TEXT = r"""
## 7. What to take away

ReCoSplat builds a renderable 3D scene from a moving camera in one pass per chunk, with or without given poses. On this room it places held-back views well, finds its own camera path with small errors and keeps its memory small with a cache that the formula counts exactly. Its limits are just as visible: what the camera never saw stays empty, the scene keeps every Gaussian so memory grows with the stream, the released weights work at 224 x 224 pixels, and a wrong pose fades points instead of moving them.

The full tutorial, with streams of up to 256 pictures, a comparison with the offline method AnySplat, speed on large GPUs and the reproduction of the paper's RealEstate10K rows, is in the repository [intelligentmachinevision](https://github.com/anatolicvs/intelligentmachinevision) under `perception/recosplat`.
"""

CHECKS_TEXT = r"""
## Appendix A: checks of this run

Two checks keep the measurements honest. The cache bytes in the running model must equal the count of `kv_cache.py`, and with the render hidden, a wrong pose must not change a single point.
"""

CHECKS = r'''
res = json.loads((OUT / "results.json").read_text())
blind = [r for r in res["probe"] if r["arm"] == "blind"]
checks = {"cache bytes in the model equal the count": all(r["cache_mb"] == r["counted_mb"] for r in res["cache"]),
          "with the render hidden, a turn changes no point": all(r["corrected_share"] == 0 for r in blind)
          and len({r["kept_share"] for r in blind}) == 1}
for name, ok in checks.items():
    print(f"{'passed' if ok else 'FAILED'}: {name}")
'''

CHECKS_AFTER = r"""
Both lines should read "passed". The repository runs the same checks on its own GPU runs, together with 64 tests of the helper modules.
"""

SUMMARY = r'''
TIMES.update(scene_s=CELL_SECONDS[0], demo_s=CELL_SECONDS[1], measure_s=CELL_SECONDS[2], total_s=round(time.time() - T0))
stream = json.loads((OUT / "stream.json").read_text())
cap = tuple(res["capability"])
(OUT / "run_summary.json").write_text(json.dumps({
    "gpu": res["gpu"], "capability": res["capability"], "torch": res["torch"], "times_s": TIMES,
    "attention": "float32 fallback" if cap < (8, 0) or os.environ.get("RECOSPLAT_NO_FLASH") == "1" else "flash, bfloat16",
    "memory_limit_gb": float(os.environ["RECO_NB_MEMORY_GB"]) if "RECO_NB_MEMORY_GB" in os.environ else None,
    "weights_from": source, "renderer": backend, "user": "root" if os.environ.get("USER") == "root" else "not root",
    "stream": stream, "modes": res["modes"], "cache": res["cache"], "probe": res["probe"], "checks": checks}, indent=1) + "\n")
(OUT / "room_s0.npz").unlink()
print(json.dumps(TIMES))
'''

CLOSING = r"""
## Appendix C: licenses and sources

| Part | Source | License |
|---|---|---|
| Helper modules of this notebook | [anatolicvs/intelligentmachinevision](https://github.com/anatolicvs/intelligentmachinevision) | Apache-2.0 |
| ReCoSplat code | [peelstnac/ReCoSplat](https://github.com/peelstnac/ReCoSplat) at `__COMMIT__`, fetched at run time | none stated: all rights stay with the authors |
| ReCoSplat weights | [chfrn/ReCoSplat](https://huggingface.co/chfrn/ReCoSplat) at `__WEIGHTS__`, downloaded at run time | MIT (tag of the model card) |
| gsplat 1.5.3 | [nerfstudio-project/gsplat](https://github.com/nerfstudio-project/gsplat) | Apache-2.0 |
| MuJoCo 3.3.7 | [google-deepmind/mujoco](https://github.com/google-deepmind/mujoco) | Apache-2.0 |

The notebook holds no line of the ReCoSplat code: that repository states no license, so the notebook fetches it while it runs and only calls it. The room and its textures come from `room.py` of this tutorial.
"""


def compare_cell() -> str:
    """The comparison table, with the repository and paper values read from the results files at build time."""
    modes = json.loads((RESULTS / "modes.json").read_text())
    re10k = json.loads((RESULTS / "re10k.json").read_text())
    rows = {r["mode"]: r for r in modes["scenes80"] if r["family"] == "room" and r["n_views"] == 64 and r["model"] == "recosplat"}
    keys = ("known_psnr", "refined_psnr", "rot_err_deg")
    repo = {mode: {k: [round(r[k]["mean"], 2), round(r[k]["ci95"], 2), round(r["seed0"][k], 2)] for k in keys if k in r}
            for mode, r in rows.items()}
    gpu = {g for r in rows.values() for g in r["gpu"]}.pop().replace("NVIDIA ", "")
    paper = {c["mode"]: [c["published"], round(c["measured"], 2)] for c in re10k["comparison"]
             if c["protocol"] == "re10k_64" and c["metric"] == "psnr"}
    return r'''
REPO_ROOMS = __REPO__        # 64 pictures: mean and half width of the 95 % interval over 16 rooms, then room 0 alone
PAPER_RE10K = __PAPER__      # RealEstate10K, 64 pictures, PSNR: [paper, the repository's run of the upstream evaluation]


def compare_table():
    res = json.loads((OUT / "results.json").read_text())
    here = {r["mode"]: r for r in res["modes"] if r["n_views"] == 64}

    def ci(x):
        import statistics
        assert len(x) == 16
        half = 2.131 * statistics.stdev(x) / len(x) ** 0.5   # Student t, 15 degrees of freedom
        return f"{statistics.mean(x):.1f} ± {half:.1f}"

    lines = ["| Input mode | Score | This notebook: room 0 | Repository: room 0 | Repository: 16 rooms | "
             "Paper, RealEstate10K (repository run) |", "|---|---|---|---|---|---|"]
    for mode, name in (("posed_calibrated", "given poses, given K"), ("unposed_calibrated", "own poses, given K"),
                       ("unposed_uncalibrated", "own poses, own K")):
        for key, label in (("known", "PSNR at the true pose (dB)"), ("refined", "PSNR after refinement (dB)")):
            if f"{key}_psnr_views" not in here[mode]:
                continue
            repo = REPO_ROOMS[mode][f"{key}_psnr"]
            paper = PAPER_RE10K.get(mode) if (key == "refined") == (mode != "posed_calibrated") else None
            paper = f"{paper[0]:.2f} ({paper[1]:.2f})" if paper else "not reported"
            lines.append(f"| {name} | {label} | {ci(here[mode][f'{key}_psnr_views'])} | {repo[2]:.1f} | "
                         f"{repo[0]:.1f} ± {repo[1]:.1f} | {paper} |")
        if mode != "posed_calibrated":
            rot = REPO_ROOMS[mode]["rot_err_deg"]
            lines.append(f"| {name} | rotation error (degrees) | {here[mode]['rot_err_deg']:.2f} | {rot[2]:.2f} | "
                         f"{rot[0]:.2f} ± {rot[1]:.2f} | the paper gives a pose AUC instead |")
    display(Markdown("\n".join(lines)))
    f32 = tuple(res["capability"]) < (8, 0) or os.environ.get("RECOSPLAT_NO_FLASH") == "1"
    print(f"Repository columns: __GPU__, attention in bfloat16 (flash). This notebook: {res['gpu']}, attention in "
          f"{'float32' if f32 else 'bfloat16 (flash)'}")
'''.replace("__REPO__", json.dumps(repo)).replace("__PAPER__", json.dumps(paper)).replace("__GPU__", gpu)


def compare_after() -> str:
    """The text after the comparison table, with the float32 rows of the repository (room, 64 views)."""
    rows = {r["mode"]: r for r in json.loads((RESULTS / "float32.json").read_text())
            if r["family"] == "room" and r["n_views"] == 64}
    d = lambda mode: rows[mode]["known_psnr"]["float32_minus_flash"]
    f = lambda x: f"{x['mean']:+.2f} ± {x['ci95']:.2f}"
    return COMPARE_AFTER.replace("__F32_CAL__", f(d("unposed_calibrated")))


def local_test_text() -> str:
    if not PROOF.exists():
        return ""
    runs = json.loads(PROOF.read_text())["runs"]
    lines = ["## Appendix B: test runs of this notebook", "",
             "Before the upload we ran every cell with `jupyter nbconvert --execute`, once as a normal user and once as "
             "`root`, which is the user on Kaggle. A T4 has no flash attention in bfloat16, so the test forced the same "
             "float32 attention that runs on a T4, and it limited the GPU memory of the model to "
             f"{min(r['memory_limit_gb'] for r in runs)} GB, about what a T4 offers. We had no T4 for the test, and the "
             "GPU below is much faster, so expect the cells to take longer on Kaggle.", "",
             "| GPU | Attention | USER | Weights from | Setup (s) | Section 2 (s) | Section 4 (s) | All cells (min) |",
             "|---|---|---|---|---|---|---|---|"]
    for r in runs:
        t = r["times_s"]
        lines.append(f"| {r['gpu']} | {r['attention']} | {r['user']} | {r['weights_from']} | "
                     f"{t['install_s'] + t['weights_s']} | {t['demo_s']} | {t['measure_s']} | {t['total_s'] / 60:.1f} |")
    return "\n".join(lines)


def cells() -> list[tuple[str, str, bool]]:
    """(kind, text, hidden) of each cell. Hidden code cells fold away on Kaggle."""
    commit = UPSTREAM["commit"][:7]
    files = "%%lesson_files\n" + "".join(f"{FILE_MARK}{p}\n" + (REPO / p).read_text() for p in CARRIED)
    out = [("markdown", INTRO.replace("__COMMIT__", commit).replace("__WEIGHTS__", PINS["weights"]["commit"][:7]), False), ("markdown", SETUP_TEXT, False),
           ("code", SETUP.replace("__SOURCE__", SOURCE_FOLDER).replace("__PINS__", json.dumps(PINS, indent=1))
            .replace("__MARK__", FILE_MARK), True),
           ("code", CLONE, True), ("code", files, True), ("code", TOOLS, True), ("code", compare_cell(), True),
           ("markdown", SCENE_TEXT, False), ("code", SCENE, False), ("markdown", SCENE_AFTER, False),
           ("markdown", MODEL_TEXT, False), ("code", MODEL_CELL, False), ("markdown", MODEL_AFTER, False),
           ("markdown", HELD_TEXT, False), ("code", HELD, False), ("markdown", HELD_AFTER, False),
           ("markdown", TURN_TEXT, False), ("code", TURN, False), ("markdown", TURN_AFTER, False),
           ("markdown", DEPTH_TEXT, False), ("code", DEPTH, False), ("markdown", DEPTH_AFTER, False),
           ("markdown", PATH_TEXT, False), ("code", PATH, False), ("markdown", PATH_AFTER, False),
           ("markdown", MEASURE_TEXT, False), ("code", MEASURE, False), ("markdown", MEASURE_AFTER, False),
           ("code", COMPARE, False), ("markdown", compare_after(), False),
           ("markdown", CACHE_TEXT, False), ("code", CACHE, False), ("markdown", CACHE_AFTER, False),
           ("markdown", PROBE_TEXT, False), ("code", PROBE, False), ("markdown", PROBE_AFTER, False),
           ("markdown", CLOSING_TEXT, False), ("markdown", CHECKS_TEXT, False), ("code", CHECKS, False),
           ("markdown", CHECKS_AFTER, False), ("code", SUMMARY, True)]
    test = local_test_text()
    if test:
        out.append(("markdown", test, False))
    out.append(("markdown", CLOSING.replace("__COMMIT__", commit).replace("__WEIGHTS__", PINS["weights"]["commit"][:7]),
                False))
    return [(kind, text.strip("\n") + ("\n" if text.startswith("%%lesson_files") else ""), hidden)
            for kind, text, hidden in out]


def build() -> dict:
    nb = []
    for i, (kind, text, hidden) in enumerate(cells()):
        cell = {"cell_type": kind, "id": f"cell-{i:02d}", "metadata": {}, "source": text.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
            if hidden:
                cell["metadata"] = {"jupyter": {"source_hidden": True}, "_kg_hide-input": True}
        nb.append(cell)
    return {"cells": nb, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def kernel_metadata() -> dict:
    return {"id": f"{KAGGLE_USER}/{SLUG}", "title": TITLE, "code_file": f"{SLUG}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": "true", "enable_gpu": "true", "enable_tpu": "false",
            "enable_internet": "true", "machine_shape": "NvidiaTeslaT4", "dataset_sources": [],
            "competition_sources": [], "kernel_sources": []}


def outputs() -> dict[str, str]:
    return {f"{SLUG}.ipynb": json.dumps(build(), indent=1, ensure_ascii=False) + "\n",
            "kernel-metadata.json": json.dumps(kernel_metadata(), indent=2) + "\n"}


def stage(out: pathlib.Path) -> None:
    """The kernel folder (notebook, metadata). Nothing is uploaded; the notebook downloads the weights itself."""
    kernel = out / "kernel"
    kernel.mkdir(parents=True, exist_ok=True)
    for name, text in outputs().items():
        (kernel / name).write_text(text)
    print(f"staged {kernel}")


def collect(folders: list[pathlib.Path]) -> dict:
    runs = []
    for folder in folders:
        s = json.loads((folder / "recosplat_out/run_summary.json").read_text())
        big = max(r["n_views"] for r in s["modes"])
        runs.append({"gpu": s["gpu"], "capability": ".".join(map(str, s["capability"])), "torch": s["torch"],
                     "attention": s["attention"], "user": s["user"], "memory_limit_gb": s["memory_limit_gb"],
                     "weights_from": s["weights_from"], "renderer": s["renderer"], "times_s": s["times_s"],
                     "peak_gb": max(r["peak_gb"] for r in s["modes"] + s["cache"]), "stream": s["stream"],
                     "checks": s["checks"],
                     "psnr_at_most_views": {r["mode"]: round(r["known_psnr"], 3) for r in s["modes"] if r["n_views"] == big},
                     "probe": s["probe"]})
    out = {"what": "Runs of the complete notebook with jupyter nbconvert --execute", "runs": runs}
    PROOF.parent.mkdir(parents=True, exist_ok=True)
    PROOF.write_text(json.dumps(out, indent=1) + "\n")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--markdown", type=pathlib.Path)
    ap.add_argument("--stage", type=pathlib.Path)
    ap.add_argument("--collect", type=pathlib.Path, nargs="+")
    a = ap.parse_args()
    if a.collect:
        collect(a.collect)
    if a.markdown:
        a.markdown.write_text("\n\n".join(text for kind, text, _ in cells() if kind == "markdown") + "\n")
        return 0
    files = outputs()
    if a.check:
        old = [n for n, text in files.items() if not (NOTEBOOKS / n).exists() or (NOTEBOOKS / n).read_text() != text]
        print(f"old: {old}" if old else "notebooks/ is up to date")
        return 1 if old else 0
    NOTEBOOKS.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (NOTEBOOKS / name).write_text(text)
    print(f"wrote {', '.join(files)}")
    if a.stage:
        stage(a.stage)
    return 0


if __name__ == "__main__":
    sys.exit(main())
