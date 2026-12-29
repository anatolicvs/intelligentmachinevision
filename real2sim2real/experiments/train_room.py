"""Train a room from a film: 300,000 3D Gaussians, 15,000 steps, full pictures.

    pip install gsplat==1.5.3 safetensors pillow
    python train_room.py WORK room.safetensors            # 300,000 Gaussians
    python train_room.py WORK small.safetensors 75000     # another number of Gaussians
    python train_room.py WORK room.safetensors 300000 1   # another seed than 0

WORK is a folder with photos/*.jpg and cameras.npz (lens, camera places, spots). cameras_unseen_films.py writes such folders.
gsplat compiles its GPU part at the first start, so the machine needs a CUDA toolkit and a C++ compiler.
Every eighth photo stays hidden. The script prints the PSNR on those hidden photos. The file WORK/seen.txt can name
the photos that teach the room, if not all others shall do it.
"""
import math
import os
import sys
import time
from pathlib import Path

os.environ["TERM"] = "dumb"                                    # no moving text while gsplat compiles
import gsplat
import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file
from torch.nn.functional import conv2d, normalize

work, result = Path(sys.argv[1]), sys.argv[2]
STEPS, MOST = 15000, int(sys.argv[3]) if len(sys.argv) > 3 else 300_000
SEED = int(sys.argv[4]) if len(sys.argv) > 4 else 0
gpu = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32, device="cuda")
torch.manual_seed(SEED)
dice = np.random.default_rng(SEED)

data = np.load(work / "cameras.npz")
K, T = gpu(data["K"]), torch.linalg.inv(gpu(data["cams"]))
paths = sorted((work / "photos").glob("*.jpg"))
photos = [gpu(Image.open(p)) / 255 for p in paths]
h, w = photos[0].shape[:2]
hidden = list(range(4, len(photos), 8))
seen = [i for i in range(len(photos)) if i not in hidden]
if (work / "seen.txt").exists():                               # a list of names, if fewer photos may teach the room
    seen = [i for i, p in enumerate(paths) if p.name in (work / "seen.txt").read_text().split()]

# Start: one Gaussian on each measured spot, and 60,000 at random places for walls without spots. A small room starts with fewer.
many = min(60000, MOST // 2)
far = normalize(torch.randn(many, 3, device="cuda"), dim=1) * (torch.rand(many, 1, device="cuda") * 3 + 0.6)
some = dice.permutation(len(data["spots"]))[:MOST // 2]
place = torch.cat([gpu(data["spots"][some]), far])
colour = torch.cat([gpu(data["colours"][some]) / 255, torch.rand(many, 3, device="cuda")])
gap = torch.cat([torch.cdist(a, place).topk(4, largest=False)[0][:, 1:].mean(1) for a in place.split(4000)]).clamp(1e-4, 0.2)
gaussians = torch.nn.ParameterDict({
    "means": place, "scales": gap.log()[:, None].repeat(1, 3), "quats": normalize(torch.randn(len(place), 4, device="cuda"), dim=1),
    "opacities": torch.logit(torch.full((len(place),), 0.3, device="cuda")), "colors": torch.logit(colour.clamp(0.02, 0.98))}).cuda()

rate = {"means": 6.4e-5, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "colors": 1e-2}
nudge = {k: torch.optim.Adam([gaussians[k]], lr=r, eps=1e-15) for k, r in rate.items()}
slower = torch.optim.lr_scheduler.ExponentialLR(nudge["means"], 0.01 ** (1 / STEPS))
mover = gsplat.MCMCStrategy(cap_max=MOST, refine_start_iter=500, refine_stop_iter=int(0.8 * STEPS), refine_every=100, noise_lr=1e5)   # moves useless Gaussians to better places
state = mover.initialize_state()


def render(view, background=None):
    return gsplat.rasterization(gaussians["means"], gaussians["quats"], gaussians["scales"].exp(), gaussians["opacities"].sigmoid(), gaussians["colors"].sigmoid(),
                                T[view][None], K[None], w, h, packed=False, backgrounds=background)


bell = torch.exp(-(torch.arange(11, device="cuda") - 5.0) ** 2 / 4.5)
bell = (bell[:, None] * bell[None] / bell.sum() ** 2)[None, None].repeat(3, 1, 1, 1)


def ssim(a, b):
    """Likeness of the structure of two pictures, 1 for equal ones."""
    a, b = [x.permute(2, 0, 1)[None] for x in (a, b)]
    blur = lambda x: conv2d(x, bell, padding=5, groups=3)
    ma, mb = blur(a), blur(b)
    return ((2 * ma * mb + 1e-4) * (2 * (blur(a * b) - ma * mb) + 9e-4) / ((ma**2 + mb**2 + 1e-4) * (blur(a * a) - ma**2 + blur(b * b) - mb**2 + 9e-4))).mean()


def score():
    with torch.no_grad():
        return np.mean([-10 * math.log10(((render(v)[0][0].clamp(0, 1) - photos[v]) ** 2).mean()) for v in hidden])


start = time.time()
for step in range(STEPS):
    view = seen[dice.integers(len(seen))]
    picture, _, info = render(view, torch.rand(1, 3, device="cuda"))         # a random background: holes must not hide behind it
    loss = 0.8 * (picture[0] - photos[view]).abs().mean() + 0.2 * (1 - ssim(picture[0], photos[view]))
    loss = loss + 0.01 * gaussians["opacities"].sigmoid().mean() + 0.01 * gaussians["scales"].exp().mean()
    loss.backward()
    for n in nudge.values():
        n.step(); n.zero_grad(set_to_none=True)
    slower.step()
    mover.step_post_backward(gaussians, nudge, state, step, info, lr=slower.get_last_lr()[0])
    if step % 3000 == 2999:
        print(f"step {step + 1}: {len(gaussians['means']):,} Gaussians, PSNR on {len(hidden)} hidden photos {score():.2f} dB, {time.time() - start:.0f} s", flush=True)

a, b, c, d = normalize(gaussians["quats"].detach(), dim=1).T
turn = torch.stack([1 - 2 * (c * c + d * d), 2 * (b * c - a * d), 2 * (b * d + a * c), 2 * (b * c + a * d), 1 - 2 * (b * b + d * d), 2 * (c * d - a * b),
                    2 * (b * d - a * c), 2 * (c * d + a * b), 1 - 2 * (b * b + c * c)], 1).view(-1, 3, 3)
save_file({"place": gaussians["means"].detach().contiguous(), "axes": (turn * gaussians["scales"].detach().exp()[:, None]).contiguous(),
           "solid": gaussians["opacities"].detach().sigmoid().contiguous(), "colour": gaussians["colors"].detach().sigmoid().contiguous(), "cams": gpu(data["cams"]), "lens": K.contiguous()}, result)
