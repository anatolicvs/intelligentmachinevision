"""Story of the Kaggle notebook p3_sensors: lessons 07, 08 and 15 (ours, Apache-2.0)."""

from physical_ai.kaggle.stories import helper, md, sim

TITLE = "How a simulated robot sees: depth rays, synthetic labels and a CT twin"

INTRO = """
A robot that learns in simulation never touches the world. Everything it knows comes from numbers that a simulator
computes for it: the depth of each camera pixel, the range of each lidar beam, the box around each object in a
training image, the shape of an organ in a medical scene. Those numbers are easy to trust, and they can be wrong
without a single error message. A camera cannot see a wall that has no visual. A lidar runs straight through a
poster that nobody gave a collider. A randomizer draws negative light. A scan imported in millimetres turns a
patient into a building.

This notebook walks through three such places, each with code you can run on a 4-core CPU:

1. A depth camera and a lidar measure the same thing: the distance along a ray to the first surface. We build a
   small ray caster, compare it pixel by pixel with the renderer of the Newton physics engine, and watch two lidar
   models disagree about the same room.
2. A synthetic data set is a program. We catch a randomizer that draws impossible values, label 50 rendered scenes
   straight from their ID images, and score a detector with average precision, error bars included.
3. A CT label volume becomes a patient twin: closed meshes in metres. A ball dropped on the belly lands where the
   geometry says it should, and the same volume gives an X-ray image with a guide wire in the vessel.

The code comes from lessons 07, 08 and 15 of the folder `physical_ai/` of the repository. The lessons restate ideas
of the NVIDIA Physical AI learning paths in their own words; the phantom of part 3 is our own analytic shape, not
patient data.
"""

CELLS = [
    md("""
## 1. A depth pixel and a lidar beam are both one ray

Our test room has a floor, a crate, a ball, a pillar and a cabinet. Two more objects carry the trap of this part.
A poster stands in front of the cabinet: it has a visual but no collider, like a mesh that someone imported and
forgot to make solid. A safety barrier stands behind the camera: it has a collider but no visual, like an invisible
wall that keeps robots out of an area. The next cell lists the shapes with their two flags and renders the room with
Newton's own ray tracer, once from a high corner and once from the sensor camera of the lesson.
"""),
    sim("newton", '''
import json
import math
import numpy as np
from physical_ai import course
from physical_ai.common import plots
from physical_ai.kaggle import render

m = course.load("07")                  # our solution of lesson 07: rays, ray caster, lidar scan
h = course.sibling("07", "helpers")    # the room, the camera, and wrappers around Newton and MuJoCo
scene = h.room_scene()
for s in scene:
    print(f"{s.label:8s} {s.kind:6s} visual={s.visual!s:5s} collider={s.collision}")

model, _ = h.newton_model(scene)       # the same shapes as static Newton shapes, flags included
cam = h.room_camera(160, 120)          # focal length 50, horizontal aperture 36: the sensor camera
overview = render.NewtonCamera(model, 400, 300, fov_deg=55.0, checker_shapes=[0])
sensor = render.NewtonCamera(model, 400, 300, fov_deg=2 * math.degrees(math.atan(18 / 50)), checker_shapes=[0])
state = model.state()
show(render.side_by_side(
    render.caption(overview.render(state, eye=(-3.6, -3.4, 3.4), target=(2.0, 0.3, 0.5)), "the room from a corner"),
    render.caption(sensor.render(state, eye=cam.pos, target=(2.8, 0.5, 0.6)), "what the sensor camera sees")))
'''),
    md("""
The barrier does not appear in either picture, and that is correct: a camera only sees shapes with a visual. From the
sensor position the poster hides the cabinet completely. Keep both facts in mind; the lidar below will see the room
differently.

A pinhole camera turns into rays with four numbers. USD describes a camera by its focal length $f$ and its
horizontal and vertical apertures $a_h, a_v$ (film sizes). For an image of $W \\times H$ pixels the focal length in
pixels is $f_x = f\\,W / a_h$ and $f_y = f\\,H / a_v$, and pixel $(u, v)$ gets the ray

$$d(u, v) \\propto \\left(\\frac{u + 0.5 - W/2}{f_x},\\; -\\frac{v + 0.5 - H/2}{f_y},\\; -1\\right)$$

in the camera frame (the camera looks along its $-Z$ axis). The depth of the pixel is the distance along that ray
to the nearest surface the camera can see. Our caster solves that in closed form for planes, spheres and boxes with
NumPy. Newton's `SensorCamera` does the same job in its own Warp kernel, so the two make a fair test of each other.
"""),
    sim("newton", '''
K = m.intrinsics(cam.focal_length, cam.horizontal_aperture, cam.vertical_aperture, cam.width, cam.height)
print({k: round(v, 3) for k, v in K.items()})
ours = m.render(scene, cam)                       # NumPy: one ray per pixel, the nearest visual surface wins
theirs = h.newton_render(scene, cam, "cpu")       # Newton builds its own rays from the same lens numbers

same = ours["ids"] == theirs["ids"][0]
hit = same & (ours["ids"] >= 0)
gap = np.abs(ours["depth"][hit] - theirs["depth"][0][hit])
print(f"pixels with the same first surface: {same.sum()} of {same.size}")
print(f"largest depth difference on those pixels: {gap.max() * 1e3:.3f} mm "
      f"(relative {np.max(gap / ours['depth'][hit]):.1e}; Newton works in float32)")
'''),
    helper("newton", '''
import matplotlib.colors as mcolors

def depth_figure(ours, theirs, scene):
    fig, ax = plots.figure(11.0, 3.2, ncols=3)
    finite = lambda d: np.where(np.isfinite(d), d, np.nan)
    for a, img, title in ((ax[0], ours["depth"], "our ray caster: depth [m]"),
                          (ax[1], theirs["depth"][0], "Newton SensorCamera: depth [m]")):
        im = a.imshow(finite(img), cmap="viridis", vmin=1.5, vmax=6.0)
        a.set_title(title, fontsize=9)
    fig.colorbar(im, ax=ax[:2], fraction=0.025)
    palette = [(0.85, 0.85, 0.85)] + [tuple(c) for c in model.shape_color.numpy()[1:]]   # Newton's colours
    ax[2].imshow(ours["ids"] + 1, cmap=mcolors.ListedColormap([(1.0, 1.0, 1.0)] + palette), vmin=0,
                 vmax=len(scene), interpolation="nearest")
    for k in np.unique(ours["ids"][ours["ids"] >= 0]):
        rr, cc = np.nonzero(ours["ids"] == k)
        ax[2].text(cc.mean(), rr.mean(), scene[k].label, ha="center", va="center", fontsize=8, color="white",
                   bbox={"facecolor": "black", "alpha": 0.45, "pad": 1, "linewidth": 0})
    ax[2].set_title("shape index of the first surface", fontsize=9)
    for a in ax:
        a.set_xticks([])
        a.set_yticks([])
    return fig

show(depth_figure(ours, theirs, scene))
'''),
    md("""
The two depth images are the same picture: same first surface on every pixel, and depths that agree to a fraction of
a millimetre over several metres. The small rest is the float32 arithmetic of Newton, which carries about seven
significant digits. Notice what the camera measures: floor, crate, ball and poster. The barrier is not in the image,
even though a robot would crash into it.

A planar lidar is the same cast with other rays: 720 beams in a horizontal plane at the height of the sensor. What
changes between simulators is which surfaces count. A physics lidar (the PhysX lidar of Isaac Sim) asks the collision
system, so it hits colliders. A render-based lidar asks the renderer, so it hits visuals. The next cell scans the room
both ways from the same spot and writes the ranges the way ROS expects them (REP 117: `+inf` for "no return").
"""),
    sim("newton", '''
origin = (0.6, 0.0, 0.5)
scans = {}
for surfaces in ("collision", "visual"):
    angles, ranges = m.scan(scene, origin, 0.0, 720, 0.05, 30.0, surfaces)
    dirs = np.stack([np.cos(angles), np.sin(angles), np.zeros_like(angles)], axis=1)
    _, ids = m.cast(np.asarray(origin), dirs, scene, surfaces)
    scans[surfaces] = (angles, ranges)
    counts = {scene[k].label: int((ids == k).sum()) for k in np.unique(ids[ids >= 0])}
    print(f"{surfaces:9s} lidar: {np.isfinite(ranges).sum()} returns, {np.sum(ranges == np.inf)} beams with +inf, "
          f"beams per object {counts}")
'''),
    helper("newton", '''
from matplotlib.collections import LineCollection

def sweep_frames(scene, origin, scans, steps=30):
    """Top view, both lidars side by side; the beams appear in the order of the scan."""
    colors = {"collision": plots.COLORS["data"], "visual": plots.COLORS["weight"]}
    o = np.asarray(origin)[:2]
    n = len(next(iter(scans.values()))[0])
    frames = []
    for k in list(range(1, steps + 1)) + [steps] * 10:
        upto = n * k // steps
        fig, axes = plots.figure(8.0, 4.0, ncols=2)
        for ax, (name, (angles, ranges)) in zip(axes, scans.items()):
            h._draw_scene_top(ax, scene)
            a, r = angles[:upto], ranges[:upto]
            hit = np.isfinite(r)
            ends = o + np.where(hit, r, 1.0)[:, None] * np.stack([np.cos(a), np.sin(a)], axis=1)
            ax.add_collection(LineCollection(np.stack([np.broadcast_to(o, ends.shape), ends], axis=1)[~hit],
                                             colors="#c8c8c8", linewidths=0.3))
            ax.add_collection(LineCollection(np.stack([np.broadcast_to(o, ends.shape), ends], axis=1)[hit],
                                             colors=colors[name], linewidths=0.4, alpha=0.6))
            ax.plot(ends[hit, 0], ends[hit, 1], ".", color=colors[name], ms=2)
            ax.plot(*o, "k^", ms=6)
            ax.set_title(f"{name} lidar", fontsize=9)
            ax.set_aspect("equal")
            ax.set_xlim(-2.6, 5.2)
            ax.set_ylim(-3.2, 3.2)
            ax.set_xticks([])
            ax.set_yticks([])
        fig.suptitle("dashed outline: no collider (poster); outline without fill: no visual (barrier)", fontsize=8)
        frames.append(plots.frame_of(fig))
    return frames

show_gif(sweep_frames(scene, origin, scans), fps=12)
'''),
    md("""
Watch the left panel: the physics lidar finds the barrier on the left (it has a collider) and shoots straight
through the poster at the upper right, so it reaches the cabinet behind it. The render-based lidar on the right does the
opposite: it stops at the poster and never sees the barrier. Neither sensor is broken. They answer different
questions, and a navigation stack that trusts the wrong one either drives into the invisible wall or plans around a
poster that a robot could push aside. The fix is never in the sensor; it is in the flags of the scene.

One room is one sample. To check that the agreement with Newton is not luck, the next cell renders 20 random scenes
(the scene sampler of lesson 08: crates and balls on a floor, a camera on a ring around them) with both casters and
reports the spread over scenes.
"""),
    sim("newton", '''
h8 = course.sibling("08", "helpers")         # the scene sampler of lesson 08 (NumPy only)
rng = np.random.default_rng(7)
share, outline, worst, differing = [], [], [], 0
for _ in range(20):
    s, c = h8.sample_scene(rng)
    c = h.Camera(c.focal_length, c.horizontal_aperture, c.vertical_aperture, 160, 120, c.rot, c.pos)
    a, b = m.render(s, c), h.newton_render(s, c, "cpu")
    differ = a["ids"] != b["ids"][0]
    edges = np.zeros_like(differ)              # pixels next to a change of the shape index
    edges[:, 1:] |= a["ids"][:, 1:] != a["ids"][:, :-1]
    edges[:, :-1] |= a["ids"][:, 1:] != a["ids"][:, :-1]
    edges[1:] |= a["ids"][1:] != a["ids"][:-1]
    edges[:-1] |= a["ids"][1:] != a["ids"][:-1]
    both = ~differ & (a["ids"] >= 0)
    share.append(1.0 - differ.mean())
    differing += int(differ.sum())
    outline.append(bool(np.all(edges[differ])))
    worst.append(float(np.max(np.abs(a["depth"][both] - b["depth"][0][both]))))
print(f"same first surface: {min(share):.4%} to {max(share):.4%} of the pixels over 20 scenes "
      f"(mean {np.mean(share):.4%})")
print(f"pixels with a different first surface: {differing} of {20 * 160 * 120}; "
      f"each of them on an object outline: {all(outline)}")
print(f"largest depth difference: {min(worst) * 1e3:.3f} mm to {max(worst) * 1e3:.3f} mm per scene")

committed = json.load(open("../reference/lesson07_sensors/results.json"))["depth"]["newton_cpu"]
print(f"the room above, live: {int((~same).sum())} pixels differ, largest gap {gap.max() * 1e3:.4f} mm; "
      f"committed in the repository: {committed['id_mismatch']} pixels, {committed['max_abs_m'] * 1e3:.4f} mm")
'''),
    md("""
Over the random scenes the two casters pick the same first surface on every pixel, or differ only on a few pixels of
an object outline, where a ray grazes an edge and float32 rounding decides which side it lands on; the cell prints
the count. The depth differences stay below a millimetre at distances of several metres.
The last line puts the live numbers of the room next to the numbers that the repository committed for the same
render: they match.

## 2. A synthetic data set is a program you can check

Synthetic training data comes out of three programs in a row: a randomizer that draws scenes, a renderer that turns
them into images and ID images, and a scorer that turns detections into a number such as average precision. Each of
the three can be wrong without an error message, so we check each one.

The first check needs no render at all. Here are the randomizer settings of a typical Replicator tutorial, written as
distributions (the lesson restates the values of the course pages). The audit reports the mean, the spread and the
share of draws below zero.
"""),
    sim("pora", '''
import json
import math
import numpy as np
from physical_ai import course
from physical_ai.common import plots
from physical_ai.kaggle import render

m8 = course.load("08")                 # our solution of lesson 08: audit, labels from IDs, AP
h8 = course.sibling("08", "helpers")   # the randomizer values, the scene sampler, a detector model
L07 = course.load("07")                # the ray caster of part 1
for name, dist in h8.PAGE_RANDOMIZER.items():
    a = m8.audit(dist)
    print(f"{name:20s} {dist['kind']:8s} mean {a['mean']:10.4g}  std {a['std']:10.4g}  "
          f"below zero {a['negative_share']:.1%}  constant {a['constant']}")
'''),
    md("""
Two lines should stop you. A light intensity drawn from a normal distribution with mean 100,000 and standard
deviation 600,000 is negative 43 % of the time, and a renderer either clips those draws to darkness or does something
stranger. An object scale drawn uniformly between 0.01 and 0.01 is a constant: that "randomization" never randomizes.
Neither mistake would ever raise an exception.

Now the labels. Lesson 07's ray caster renders an ID image: each pixel holds the index of the object it shows. From
that image the labels follow without a human. The box of an object is the range of its pixel rows and columns.
Its occlusion is one minus the pixels we see over the pixels it would cover if it were alone. Its truncation compares
the pixels inside the image with the pixels on a wider canvas. The next cell renders six random scenes in colour with
MuJoCo, computes the labels from the ID images, and draws them on top.
"""),
    sim("pora", '''
COLOR = {"floor": (0.75, 0.75, 0.72, 1.0), "crate": (0.80, 0.48, 0.20, 1.0), "ball": (0.22, 0.47, 0.85, 1.0)}

def labelled_scene(rng):
    scene, cam = h8.sample_scene(rng)
    ids = h8.render_ids(scene, cam)                                    # the ID image (lesson 07 caster)
    boxes = m8.boxes_from_ids(ids)
    objects = [k for k in boxes if scene[k].label != "floor"]
    vis = m8.visibility(ids, h8.solo_counts(scene, cam, objects), h8.wide_counts(scene, cam, objects, margin=64))
    rows = [{"type": scene[k].label, "box": boxes[k], **vis[k]} for k in objects]
    mj, data = h7.mujoco_model(scene)                                  # the same shapes in MuJoCo, for colour
    mj.geom_rgba[:] = [COLOR[s.label] for s in scene]
    fov = 2 * math.degrees(math.atan(0.5 * cam.horizontal_aperture / cam.focal_length))
    rgb = render.MujocoCamera(mj, cam.width, cam.height, fov_deg=fov, groups=(1, 0, 1, 0, 0, 0),
                              checker=0.5).render(data, eye=cam.pos, target=(0.0, 0.0, 0.3))
    return rgb, rows

h7 = course.sibling("07", "helpers")
rng = np.random.default_rng(2026)
examples = [labelled_scene(rng) for _ in range(6)]
rgb, rows = examples[0]
print(m8.to_kitti(rows))
'''),
    helper("pora", '''
from matplotlib.patches import Rectangle

def label_grid(examples):
    fig, axes = plots.figure(11.0, 5.6, nrows=2, ncols=3)
    for ax, (rgb, rows) in zip(axes.ravel(), examples):
        ax.imshow(rgb)
        for r in rows:
            l, t, rr, b = r["box"]
            color = "#ffffff" if r["occlusion"] <= 0.1 else "#ffd400"
            ax.add_patch(Rectangle((l - 0.5, t - 0.5), rr - l, b - t, fill=False, edgecolor=color, linewidth=1.2))
            note = r["type"]
            if r["occlusion"] > 0.1:
                note += f" occ {r['occlusion']:.2f}"
            if r["truncation"] > 0.0:
                note += f" trunc {r['truncation']:.2f}"
            ax.text(l, t - 2, note, fontsize=6, color="black", va="bottom",
                    bbox={"facecolor": color, "alpha": 0.85, "pad": 0.5, "linewidth": 0})
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Labels from the ID image: white box fully visible, yellow box partly hidden", fontsize=9)
    return fig

show(label_grid(examples))
'''),
    md("""
Each box hugs its object because it comes from the exact pixels of that object, and an object cut by the image border
reports its truncation. The printed lines are the KITTI label format that the Isaac Sim writer produces: type,
truncation, occlusion level, then the box in pixels.

Scoring is the third program. A detector returns boxes with scores; a box counts as a true positive when it overlaps
an unmatched ground-truth box with an intersection over union of at least 0.5. Walk down the detections from the
highest score, and after each one compute precision (the share of reported boxes that are right) and recall (the
share of objects found). Average precision is the area under that precision-recall curve:

$$\\mathrm{AP} = \\sum_k (r_k - r_{k-1})\\, p_k .$$

To keep this notebook on a CPU, the detector is a model of a trained network rather than a network: it finds each
object with a probability that falls with its occlusion, moves the box corners by a few pixels, and adds a few false
boxes with low scores. The scoring code does not know the difference. The next cell rebuilds the 50 scenes of the
lesson with its own seed, so the result can be compared with the repository, and scores two detectors on them: the
model above, and a cautious one that reports only its sure hits.
"""),
    sim("pora", '''
run8 = course.sibling("08", "run")                      # the lesson's own pipeline, to get the same 50 scenes
rng = np.random.default_rng(run8.SEED)
run8.randomizer_part(m8, h8, rng)                       # consumes the random numbers in the order of run.py
labels, (scenes, _) = run8.labels_part(m8, h8, rng, 50)
print(f"{labels['scenes']} scenes, {labels['objects_in_view']} objects in view, {labels['ground_truth']} boxes "
      f"of ground truth, {labels['truncated']} truncated")

per_image = {"model": [], "cautious": []}
for sc in scenes:
    gt = np.array([g["box"] for g in sc["gt"]], float).reshape(-1, 4)
    det = h8.detector(sc["gt"], rng, sc["width"], sc["height"])
    boxes = np.array([d["box"] for d in det], float).reshape(-1, 4)
    scores = np.array([d["score"] for d in det], float)
    tp = m8.match(boxes, scores, gt, 0.5)
    sure = tp & (scores >= 0.8)                         # the cautious detector keeps only its sure hits
    per_image["model"].append((scores, tp, len(gt)))
    per_image["cautious"].append((scores[sure], tp[sure], len(gt)))

def ap_of(images):
    scores = np.concatenate([s for s, _, _ in images])
    tps = np.concatenate([t for _, t, _ in images])
    return m8.average_precision(scores, tps, sum(n for _, _, n in images)), scores, tps

boot = np.random.default_rng(0)
result = {}
for name, images in per_image.items():
    ap, scores, tps = ap_of(images)
    draws = [ap_of([images[i] for i in boot.integers(0, len(images), len(images))])[0] for _ in range(2000)]
    low, high = np.percentile(draws, [2.5, 97.5])
    at = scores >= 0.5
    result[name] = {"ap": ap, "low": low, "high": high, "scores": scores, "tps": tps,
                    "precision": tps[at].sum() / max(at.sum(), 1), "recall": tps[at].sum() / labels["ground_truth"]}
    print(f"{name:8s} detector: AP {ap:.3f}, 95 % bootstrap interval over images [{low:.3f}, {high:.3f}]; "
          f"at score 0.5: precision {result[name]['precision']:.3f}, recall {result[name]['recall']:.3f}")

committed = json.load(open("../reference/lesson08_synthetic_data/results.json"))["ap"]
print(f"committed AP of the model detector: {committed['model']['ap']:.3f}, of the cautious one: "
      f"{committed['cautious']['ap']:.3f}")
'''),
    helper("pora", '''
def pr_figure(result, n_gt):
    fig, ax = plots.figure(6.0, 4.0)
    for (name, r), color in zip(result.items(), (plots.COLORS["state"], plots.COLORS["uncertainty"])):
        recall, precision = m8.pr_curve(r["scores"], r["tps"], n_gt)
        ax.step(np.r_[0.0, recall], np.r_[precision[:1], precision], where="post", color=color,
                label=f"{name}: AP {r['ap']:.3f} [{r['low']:.3f}, {r['high']:.3f}]")
        ax.plot(r["recall"], r["precision"], "o", color=color, ms=6)
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8, loc="lower left")
    ax.set_title("Precision-recall over 50 scenes; dot: score threshold 0.5", fontsize=9)
    return fig

show(pr_figure(result, labels["ground_truth"]))
'''),
    md("""
The cautious detector is never wrong: its precision is 1.0. Yet its AP is low, because it finds only about a third
of the objects, and AP integrates precision over recall. That is why "78 % mAP" does not mean "78 % of the answers are
correct". The bootstrap interval resamples the 50 images with replacement 2,000 times and recomputes AP each time.
Its width says how much the score would move on another 50 scenes from the same generator: a validation set of 50
images pins AP down to a few points, not to the third decimal that a leaderboard prints. The AP values of this run
equal the committed ones because the scenes, the detector and the scorer all replay the same seed.

## 3. A CT scan becomes a twin you can drop things on

Medical simulators such as Isaac for Healthcare start from a segmented CT scan: a grid of label numbers, one per
voxel, with a spacing in millimetres. A physics engine wants something else: closed surfaces, in metres, in a frame
with an up axis. Three steps get there: group the labels, extract one closed surface per group, and write the surfaces
in metres. Our phantom is a small torso made of analytic shapes: a body, five vertebrae, two kidneys, a curved vessel,
and one stray blob whose label is not in the table.
"""),
    sim("newton", '''
m15 = course.load("15")                 # our solution of lesson 15
h15 = course.sibling("15", "helpers")   # the phantom, the label table, the table transform, X-ray geometry
ph = h15.phantom()
groups = m15.group_labels(ph["labels"], h15.GROUPS)
print(f"volume {ph['labels'].shape} voxels of {ph['spacing'].tolist()} mm")
print("voxels per group:", {k: v for k, v in groups["counts"].items() if v})
print("label values that the table does not know:", groups["unexpected"])
'''),
    helper("newton", '''
import matplotlib.colors as mcolors

def slice_figure(ph, groups):
    """Axial slice through the stray blob, coronal slice through the kidneys, sagittal slice through the center."""
    present = [n for n in groups["names"] if groups["counts"][n]]
    color = np.zeros(groups["map"].shape, int)                 # 0 air, 1.. present groups, last: unknown label
    for k, n in enumerate(present, start=1):
        color[groups["map"] == 1 + groups["names"].index(n)] = k
    color[np.isin(ph["labels"], groups["unexpected"])] = len(present) + 1
    cmap = mcolors.ListedColormap(["#ffffff"] + [h15.GROUP_COLORS[n] for n in present] + [h15.GROUP_COLORS["stray"]])
    i = ph["labels"].shape[0] // 2
    kidney = groups["map"] == 1 + groups["names"].index("Kidney")
    j = int(np.argmax(kidney.sum(axis=(0, 2))))
    k = int(np.argmax(np.isin(ph["labels"], groups["unexpected"]).sum(axis=(0, 1))))
    cuts = [("axial", np.s_[:, :, k], "upper"), ("coronal", np.s_[:, j, :], "lower"), ("sagittal", np.s_[i, :, :], "lower")]
    fig, axes = plots.figure(9.0, 5.6, nrows=2, ncols=3)
    for col, (title, cut, origin) in enumerate(cuts):
        axes[0, col].imshow(ph["hu"][cut].T, cmap="gray", origin=origin, vmin=-200, vmax=800)
        axes[0, col].set_title(f"CT values (HU), {title} slice", fontsize=8)
        axes[1, col].imshow(color[cut].T, cmap=cmap, vmin=0, vmax=len(present) + 1, origin=origin,
                            interpolation="nearest")
        axes[1, col].set_title(f"groups, {title} slice", fontsize=8)
    for a in axes.ravel():
        a.set_xticks([])
        a.set_yticks([])
    handles = [h15.plots_patch(h15.GROUP_COLORS[n], n) for n in present]
    handles.append(h15.plots_patch(h15.GROUP_COLORS["stray"], f"label {groups['unexpected'][0]}: not in the table"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=8, frameon=False)
    return fig

show(slice_figure(ph, groups))
'''),
    md("""
The top row is what a CT scanner gives (Hounsfield units, bright bone); the bottom row is what a segmentation adds.
The axial slice on the left passes through the stray blob (orange, upper right of the body): its label 250 belongs to
no group of the table, so a converter that only looks up known labels would silently drop it, and a body mask built
as "every label that is not air" silently swallows it. Either way, nobody is told.

Next, each group becomes a mesh. Marching cubes finds the surface at the level 0.5 of the binary mask in voxel index
space. The affine of the volume maps the vertices to millimetres, a sign test on the enclosed volume turns the faces
outward, and a factor of 0.001 gives metres. The enclosed volume of a closed mesh is a sum over its triangles,
$V = \\frac{1}{6}\\sum_f v_0 \\cdot (v_1 \\times v_2)$, which gives a check against the voxel count for free.
"""),
    sim("newton", '''
A = m15.affine(ph["spacing"], ph["origin"], ph["direction"])
masks = {"Body": ph["labels"] != 0}
for name in ("Spine", "Kidney", "Veins"):
    masks[name] = groups["map"] == 1 + groups["names"].index(name)
parts = {}
voxel_m3 = float(np.prod(ph["spacing"])) * 1e-9
for name, mask in masks.items():
    v, f = m15.mask_to_mesh(mask, A)
    topo = m15.mesh_topology(f)
    parts[name] = (v, f)
    print(f"{name:7s} {len(v):6d} vertices {len(f):6d} triangles, closed {topo['closed']!s:5s} "
          f"Euler number {topo['euler']:2d}, volume {m15.mesh_volume(v, f) * 1e6:7.3f} cm3, "
          f"voxel count {mask.sum() * voxel_m3 * 1e6:7.3f} cm3")
'''),
    md("""
Each mesh is closed (every edge belongs to exactly two triangles), and its Euler number counts its pieces: 2 for the
body, 10 for five vertebrae, 4 for two kidneys. The mesh volume sits a little below the voxel count, because marching
cubes cuts the corners of the voxel staircase; lesson 15 shows that this gap shrinks with the voxel size.

Now the meshes go into a USD stage: metres, Z up, the patient on the back on a table 0.8 m high, and a collider on
the body. Newton imports the stage the way a robot simulation would. The left picture shows the twin as a physics
engine sees it; the right one leaves the body out to show the organs inside.
"""),
    sim("newton", '''
import warnings
import warp as wp
import newton

wp.config.quiet = True
T = h15.patient_to_table()                     # LPS millimetres -> world metres, Z up, on the table top
m15.write_usd(parts, "phantom.usda", T)        # one mesh per group; the body gets a triangle-mesh collider
m15.write_usd({k: v for k, v in parts.items() if k != "Body"}, "organs.usda", T)
COLORS = {"Spine": (0.95, 0.95, 0.88), "Kidney": (0.75, 0.32, 0.60), "Veins": (0.19, 0.47, 0.86),
          "Body": (0.85, 0.76, 0.69)}

def twin(path, balls=()):
    builder = newton.ModelBuilder()
    builder.add_usd(path)
    names = [label.rsplit("/", 1)[-1] for label in builder.shape_label]
    table = builder.add_ground_plane(height=h15.TABLE_TOP_M, color=(0.86, 0.86, 0.84))
    bodies = []
    for x, z in balls:                         # small balls of 4 mm radius, free to fall
        bodies.append(builder.add_body(xform=wp.transform(wp.vec3(x, 0.0, z), wp.quat_identity())))
        builder.add_shape_sphere(bodies[-1], radius=0.004, color=(0.85, 0.15, 0.15))
    model = builder.finalize(device="cpu")
    colors = model.shape_color.numpy()
    for k, name in enumerate(names):
        colors[k] = COLORS[name]
    model.shape_color.assign(colors)
    return model, bodies

view = dict(eye=(0.065, -0.125, 0.866), target=(0.0, 0.0, 0.832))
whole, _ = twin("phantom.usda")
inside, _ = twin("organs.usda")
show(render.side_by_side(
    render.caption(render.NewtonCamera(whole, 320, 240, fov_deg=45).render(whole.state(), **view), "the twin"),
    render.caption(render.NewtonCamera(inside, 320, 240, fov_deg=45).render(inside.state(), **view),
                   "spine, kidneys, vessel")))
'''),
    md("""
A twin is only useful if physics agrees with its geometry. The test is simple: drop small balls on the belly and see
where they come to rest. A ball of radius $r$ resting on the top of the body has its center at the height of the
belly top plus $r$, so the gap between the two numbers measures how well the collider matches the mesh. The next cell
drops seven balls of 4 mm radius from 10 mm above the belly, spread along the body, simulates one second with
Newton's XPBD solver on the CPU, and records a slow-motion GIF of the first tenth of a second.
"""),
    sim("newton", '''
world = parts["Body"][0] @ T[:3, :3].T + T[:3, 3]                 # body vertices in world metres
xs = np.linspace(-0.03, 0.03, 7)
tops = np.array([world[np.abs(world[:, 0] - x) < 0.005, 2].max() for x in xs])
model, balls = twin("phantom.usda", [(float(x), float(top) + 0.01) for x, top in zip(xs, tops)])
solver = newton.solvers.SolverXPBD(model)
s0, s1, control = model.state(), model.state(), model.control()
pipeline = newton.CollisionPipeline(model)
contacts = pipeline.contacts()
camera = render.NewtonCamera(model, 320, 240, fov_deg=45)
dt, frames, lowest = 1.0 / 600.0, [], np.full(len(balls), np.inf)
for step in range(600):                                           # one second
    s0.clear_forces()
    pipeline.collide(s0, contacts)
    solver.step(s0, s1, control, contacts, dt)
    s0, s1 = s1, s0
    z = s0.body_q.numpy()[balls, 2]
    lowest = np.minimum(lowest, z)
    if step < 60 and step % 2 == 0:
        frames.append(render.caption(camera.render(s0, **view), f"t = {(step + 1) * dt * 1e3:5.1f} ms"))
show_gif(frames + frames[-1:] * 8, fps=10)

gap = z - (tops + 0.004)
print(f"rest height minus (belly top + radius), seven balls: {gap.min() * 1e6:.2f} to {gap.max() * 1e6:.2f} micrometres")
print(f"deepest dip at the impact: {(lowest - tops - 0.004).min() * 1e3:.3f} mm")
committed = json.load(open("../reference/lesson15_catheter_twin/results.json"))["usd"]["newton_drop"]
print(f"the ball over the middle, live: {gap[3] * 1e6:.2f} micrometres; committed: {committed['gap_m'] * 1e6:.2f} micrometres")
'''),
    md("""
The balls hit the belly, dip about a tenth of a millimetre into it while the solver resolves the impact, and settle.
At rest, every ball sits about one hundredth of a millimetre below the height that the mesh predicts: the printed
range runs from the smallest to the largest gap over the seven drop points, so the result holds along the whole
belly, not just at one spot. For a mesh built from 1 mm voxels that is a close match, and the ball over the middle
reproduces the committed number of the repository to the last printed digit.

One more trap deserves a cell of its own, because it is the most common one. CT data lives in millimetres, and a
stage that keeps millimetres with `metersPerUnit = 0.001` is valid USD. Newton 1.8 does not rescale such a stage; it
warns and reads the numbers as metres.
"""),
    sim("newton", '''
from pxr import Usd, UsdGeom

v, f = parts["Body"]
m15.write_usd({"Body": (v * 1e3, f)}, "body_mm.usda", np.eye(4))     # the same body, numbers in millimetres
stage = Usd.Stage.Open("body_mm.usda")
UsdGeom.SetStageMetersPerUnit(stage, 0.001)                         # ... and the stage says so
stage.Save()
m15.write_usd({"Body": (v, f)}, "body_m.usda", np.eye(4))
in_mm = h15.newton_drop("body_mm.usda", (0.0, 0.0, 100.0), seconds=0.01)
in_m = h15.newton_drop("body_m.usda", (0.0, 0.0, 0.1), seconds=0.01)
print("Newton:", in_mm["warnings"][0] if in_mm["warnings"] else "no warning")
print(f"largest vertex coordinate after import: {in_mm['max_vertex']:.2f} (millimetre stage) against "
      f"{in_m['max_vertex']:.4f} (metre stage), a factor of {in_mm['max_vertex'] / in_m['max_vertex']:.0f}")
'''),
    md("""
A patient 1,000 times too large is not subtle once you look, but anything trained in such a scene learns the wrong
scale, and no exception would ever stop the run. Writing the stage in metres, as `write_usd` does, removes
the problem at the source.

The same volume gives one more product. A fluoroscope, the live X-ray that guides a catheter, measures how much of
the beam survives the trip through the body. Along a ray from the source to a detector pixel the intensity falls as
$I = I_0\, e^{-\int \mu\, ds}$, where $\mu$ is the attenuation of each voxel (from its Hounsfield value). So an
X-ray image is again one ray per pixel, the idea of part 1, now summing what the ray crosses instead of stopping at the
first surface. The next cell computes the image of the phantom with an exact voxel walk, adds a thin guide wire in the
vessel, and checks our NumPy walk against a Warp kernel.
"""),
    sim("newton", '''
geo = h15.detector()                                     # source 400 mm in front, detector 200 mm behind the center
mu = m15.hu_to_mu(ph["hu"])
image = m15.drr(mu, A, geo)                              # line integral of mu for each of 96 x 96 pixels
wired = m15.drr(m15.hu_to_mu(h15.with_wire(ph)), A, geo)
overlay = np.array([h15.project_point(geo, c) for c in h15.vessel_centerline(np.linspace(-38.0, 38.0, 60))])
tip = h15.project_point(geo, h15.vessel_centerline(10.0))
h15.plot_drr({"the phantom": image, "with a guide wire in the vessel": wired,
              "the wire alone (difference)": wired - image}, geo, "drr.png", overlay, tip)
show("drr.png")

warp = h15.drr_warp(mu, A, geo, "cpu")
committed = json.load(open("../reference/lesson15_catheter_twin/results.json"))["drr"]
print(f"largest line integral {image.max():.4f} (committed {committed['max_line_integral']:.4f}); "
      f"darkest pixel lets {np.exp(-image.max()):.1%} of the beam through")
print(f"NumPy walk against the Warp kernel: largest difference {np.abs(warp['image'] - image).max():.1e}")
print(f"the wire removes up to {1 - np.exp(-(wired - image).max()):.1%} of the beam, the contrast-filled vessel "
      f"{committed['vessel']['max_transmission_drop']:.1%} (committed value of the lesson)")
'''),
    md("""
In these pictures dark means that little of the beam got through. The spine shows as five dark blocks. The wire is the
thin dark trace in the middle picture that the left one lacks; the right picture keeps only what the wire adds, and
there it runs up along the projected center line of the vessel (yellow) and stops at the projected tip (the pink
circle). The
kidneys are almost as dense as the tissue around them and do not show at all, and the contrast-filled vessel is only
a faint shadow: it removes a few percent of the beam, the wire about ten. In this phantom the wire, not the vessel, is the thing
an image-based navigation can follow. Our walk and the Warp kernel agree to float32 precision, and the largest line integral equals the
committed value.

## What we saw

Three different sensors turned out to be one idea. A depth pixel, a lidar beam and an X-ray pixel are each a ray, and
what the sensor reports depends on which surfaces or voxels the ray is allowed to see. The failures in this notebook
never came from the arithmetic: they came from flags (a poster without a collider, a wall without a visual), from
distributions (negative light), from scoring conventions (a perfect precision with a poor AP) and from units (a
patient in millimetres). Each one is cheap to check before training, and each check fits in a cell.

Things to try: move the lidar in the scan cell to `origin = (0.6, 0.0, 0.15)` and watch what a low sensor sees; give
the cautious detector a lower score cut than 0.8 and see its AP rise; or change `+ 0.01` to `+ 0.05` in the drop cell to drop
the balls from five centimetres and compare the dip at impact. The appendix below runs every part of the three lessons with their tests and compares each number
with the repository.
"""),
]
