"""Story of the Kaggle notebook p4_so101: lessons 09, 10 and 11 on the SO-101 arm (ours, Apache-2.0)."""

from physical_ai.kaggle.stories import helper, md, sim

TITLE = "An SO-101 arm in simulation: where a grasp can fail, what a reward teaches, and how to count success"

INTRO = """
The SO-101 is a small, open six-servo arm that many people now use to learn robot manipulation. Before such an arm
picks anything, three quiet decisions have to be right, and each one fails without an error message. A grasp is stored
relative to the object, so it has to be turned into a target the arm can actually reach, and a five-joint arm cannot
reach every orientation. A reinforcement learning environment adds up small reward terms in a fixed order, and one
wrong sign teaches the policy to do something you never wanted. And a task is a contract: what an action means, in
which order the observation is packed, and how many successes you need before a success rate means anything.

This notebook walks through all three on the Menagerie model of the SO-101 in MuJoCo, on a plain CPU. You will watch
the arm's inverse kinematics reach a box, watch a gripper hold a light box and lose a heavy one, train a small PPO
policy live and watch it balance a cart-pole, then watch the same training learn to crash on purpose after a single
reward weight changes sign. At the end come the numbers that tell a real improvement from luck: intervals on every
success rate. Each part comes from one lesson of the folder `physical_ai/` of the repository: lesson 09 (grasps),
lesson 10 (the RL environment) and lesson 11 (the SO-101 task).
"""

CELLS = [
    helper("pora", r'''
# Drawing helpers of this notebook: a ray-traced CPU camera for MuJoCo, frames drawn on top, GIFs from joint paths.
import json
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from physical_ai import course
from physical_ai.common import plots
from physical_ai.kaggle import render

TMP = tempfile.mkdtemp()
POOL = ThreadPoolExecutor(4)          # MuJoCo releases the GIL while it casts rays: four frames at a time


def committed(lesson):
    """The results.json that the repository holds for a lesson."""
    return json.loads(open(f"../reference/{lesson}/results.json").read())


def scene(xml_path, box_pose=None, box_size=None, rgba=(0.09, 0.53, 0.45, 1.0)):
    """A MuJoCo model of the file with an optional fixed box (pose: 4 x 4 in the frame of the file)."""
    spec = mujoco.MjSpec.from_file(str(xml_path))
    if box_pose is not None:
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, np.ascontiguousarray(box_pose[:3, :3]).ravel())
        body = spec.worldbody.add_body(name="box", pos=list(box_pose[:3, 3]), quat=list(q))
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[s / 2 for s in box_size], rgba=list(rgba))
    return spec.compile()


def film(model, qpos_list, eye, target, width=320, height=240, fov=40.0, shadows=True):
    """One ray-traced frame for each joint vector of qpos_list (the full qpos of the model)."""
    cam = render.MujocoCamera(model, width, height, fov_deg=fov, shadows=shadows)

    def one(qpos):
        data = mujoco.MjData(model)
        data.qpos[:] = qpos
        mujoco.mj_forward(model, data)
        return cam.render(data, eye, target)
    return list(POOL.map(one, qpos_list))


def project(points, eye, target, width, height, fov=40.0):
    """Pixel coordinates of world points in the image of render.MujocoCamera (same pinhole model)."""
    rot = render.look_at(np.asarray(eye, float), target)
    local = (np.asarray(points, float) - np.asarray(eye, float)) @ rot
    half = np.tan(np.radians(fov) / 2.0)
    u = (local[:, 0] / -local[:, 2] / half + 1.0) / 2.0 * width - 0.5
    v = (1.0 - local[:, 1] / -local[:, 2] / (half * height / width)) / 2.0 * height - 0.5
    return np.stack([u, v], axis=1)


def draw_grasps(frame, t_world_box, grasps, eye, target, fov=40.0):
    """Each grasp as an arrow along its approach axis that ends just outside the box, and a red tick along its
    closing axis (fixed jaw to moving jaw). Top grasps blue, end grasps pink."""
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    h, w = frame.shape[:2]
    for t in grasps:
        t = t_world_box @ t
        p, a, x = t[:3, 3], t[:3, 2], t[:3, 0]
        tail, tip = p - 0.075 * a, p - 0.03 * a
        color = (40, 90, 230) if a[2] < -0.5 else (190, 60, 140)
        (u0, v0), (u1, v1), (u2, v2) = project([tail, tip, tip + 0.012 * x], eye, target, w, h, fov)
        draw.line([(u0, v0), (u1, v1)], fill=color, width=3)
        d = np.array([u1 - u0, v1 - v0]) / max(1e-9, np.hypot(u1 - u0, v1 - v0))
        n = np.array([-d[1], d[0]])
        head = [(u1, v1), tuple(np.array([u1, v1]) - 9 * d + 5 * n), tuple(np.array([u1, v1]) - 9 * d - 5 * n)]
        draw.polygon(head, fill=color)
        draw.line([(u1, v1), (u2, v2)], fill=(220, 40, 40), width=3)
    return np.asarray(image)


def label(frame, text):
    return render.caption(frame, text, size=13)


def wilson(successes, trials):
    """The 95 % Wilson interval of a success rate (vla/vla_lab/benchmark_stats.py of the repository)."""
    return course.sibling("11", "helpers").benchmark_stats().wilson_interval(successes, trials)


def bootstrap_mean(values, n=4000, seed=0):
    """Mean and 95 % percentile bootstrap interval of the mean."""
    values = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (n, len(values)))].mean(axis=1)
    return float(values.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


print("drawing helpers ready")
'''),

    md("""
## 1. A grasp is a pose in the object frame

A grasp planner or a person in a grasp editor does not say "put the gripper at x = 0.2 m". It says "put the gripper
here, relative to the box": a tool frame in the box frame. Before the arm can move, that frame has to travel through
two transforms, the box pose in the world and the robot base pose in the world:

$$T_{\\text{base}\\leftarrow\\text{grasp}} = T_{\\text{world}\\leftarrow\\text{base}}^{-1}\\,
T_{\\text{world}\\leftarrow\\text{box}}\\,T_{\\text{box}\\leftarrow\\text{grasp}}$$

The lesson stores five grasps of a 3 x 6 x 5 cm box: three from the top and two from the ends. Each tool frame has
its z axis along the approach (palm to finger tips) and its x axis from the fixed jaw to the moving jaw. The next
cell loads the lesson code, places a box in front of the robot, and draws the five grasps on it.
"""),
    sim("pora", r'''
m9 = course.load("09")                 # the lesson's solution: grasp_in_base, pregrasp, pickable, friction_limit
h9 = course.sibling("09", "helpers")   # the SO-101 model, the box, the grasp set, inverse kinematics, hold trials

grasps = h9.grasp_set()
G = [h9.grasp_matrix(g) for g in grasps]          # 4 x 4 tool frames in the box frame
T_wb = h9.base_pose()                             # the robot base in the world: turned +90 degrees about z
poses = h9.box_poses(40, seed=0)                  # 40 random upright boxes in front of the robot
for g in grasps:
    print(f"{g['name']:12s} tool point in the box frame {np.round(g['position'], 3)} m, "
          f"approach axis {np.round(g['approach']).astype(int)}")

T_wo = poses[1]                                   # one box pose
T_bo = m9.invert(T_wb) @ T_wo                     # the box in the base frame (the frame of the MuJoCo model)
model = scene(h9.MENAGERIE / "scene.xml", T_bo, h9.BOX)
EYE, AIM = (0.62, -0.52, 0.42), (0.15, 0.04, 0.08)          # the camera of the wide views
home = np.zeros(model.nq)
home[model.joint("gripper").qposadr[0]] = 1.0     # all arm joints at zero, the jaw open
close_eye = T_bo[:3, 3] + np.array([0.17, -0.19, 0.17])
wide, close = film(model, [home], EYE, AIM, 320, 240)[0], film(model, [home], close_eye, T_bo[:3, 3], 320, 240)[0]
close = draw_grasps(close, T_bo, G, close_eye, T_bo[:3, 3])
show(render.side_by_side(label(wide, "the SO-101 and one box"), label(close, "five grasps: approach and closing axes")))
'''),
    md("""
Each arrow on the right is one grasp: the direction the gripper comes from, ending just outside the box, with a red
tick along the closing direction of the jaws. The three blue top grasps come straight down; the two pink end grasps
come in sideways along the long side of the box. Now take the first grasp, compose it into the base frame, back it off 5 cm along its own
approach axis to get the pre-grasp, and ask the inverse kinematics of the lesson for joint angles that reach both.
The GIF plays the solution back: home, pre-grasp, then a straight move in to the grasp. It is pure kinematics, the
joint angles set one after the other, so it shows where the solver puts the arm; the physics of holding the box comes
in the next part.
"""),
    sim("pora", r'''
T_grasp = m9.grasp_in_base(T_wb, T_wo, G[0])      # T_base_grasp of the grasp "top_centre"
T_pre = m9.pregrasp(T_grasp, h9.BACK)             # 5 cm back along its approach axis
ik_pre, ik_grasp = h9.reach(T_pre), h9.reach(T_grasp)
for name, ik in (("pre-grasp", ik_pre), ("grasp", ik_grasp)):
    print(f"{name:9s} reached: {ik['ok']}, position error {1e3 * ik['pos_err_m']:.2f} mm, "
          f"angle error {ik['ang_err_deg']:.2f} deg, joints {np.round(ik['q'], 3)} rad")

arm = [model.joint(j).qposadr[0] for j in h9.ARM]


def path(*waypoints, steps=12):
    """Joint vectors along a smooth path through the waypoints (five arm joints each)."""
    out = []
    for a, b in zip(waypoints[:-1], waypoints[1:]):
        for s in np.linspace(0.0, 1.0, steps)[1:]:
            q = home.copy()
            q[arm] = a + (b - a) * (0.5 - 0.5 * np.cos(np.pi * s))
            out.append(q)
    return out


start = home[arm]
moves = [home] * 4 + path(start, ik_pre["q"], steps=14) + path(ik_pre["q"], ik_grasp["q"], steps=10)
frames = film(model, moves + [moves[-1]] * 6, EYE, AIM)
show_gif([label(f, "inverse kinematics: home, pre-grasp, grasp") for f in frames], fps=10)
'''),
    md("""
Both targets are reached to well under the 2 mm and 3 degree tolerances of the lesson. That is not a given. The SO-101
has five arm joints, one short of the six numbers of a full pose, and its pan joint turns one vertical plane: the
wrist can only point inside the plane that holds the pan axis and the tool point. Any approach axis that leaves that
plane is out of reach, however clever the solver. The lesson calls the smallest such error the approach gap and skips
a grasp whose gap exceeds 3 degrees before it runs any inverse kinematics.

So a single grasp often fails where a set succeeds. The next cell asks, for each of the 40 random box poses, which grasp
of the set is the first one whose grasp and pre-grasp the arm can reach. It takes about half a minute, because each
check runs the solver from several start poses.
"""),
    sim("pora", r'''
pan = h9.pan_axis_xy()
start_time = time.time()
first = [m9.pickable(T_wb, T_wo, G, h9.reach, pan) for T_wo in poses]
print(f"checked {len(poses)} box poses in {time.time() - start_time:.0f} s")
print("first pickable grasp:", [grasps[i]["name"] if i is not None else "none" for i in first[:8]], "...")

share = {}
for k in (1, 3, 5):
    hits = sum(i is not None and i < k for i in first)
    low, high = wilson(hits, len(poses))
    share[k] = hits / len(poses)
    print(f"set of {k} grasp{'s' if k > 1 else ' '}: {hits:2d} of {len(poses)} poses pickable = {share[k]:.3f}, "
          f"95 % Wilson interval [{low:.3f}, {high:.3f}]")
ref = committed("lesson09_grasps")["reach"]
print(f"the repository, on 200 poses of the same generator: {ref['share']}")

h9.plot_share({f"{k} grasp{'s' if k > 1 else ''}": v for k, v in share.items()},
              np.array([p[:2, 3] for p in poses]), first, f"{TMP}/share.png")
show(f"{TMP}/share.png")
'''),
    md("""
The bars show the share of box poses that each set can pick; the map on the right shows where the boxes stood around
the robot base (the black square) and which grasp worked first. Grey dots are boxes that no grasp of the set reaches:
mostly the ones far away or turned so that every approach leaves the arm's plane. The two shifted top grasps rescue
some poses that the centre grasp misses, while the two end grasps never come first here: every pose they could reach,
a top grasp reaches already. The repository's larger run says the same.

Forty poses are a small sample, and the Wilson interval says how small: it is about thirty percentage points wide. The
repository ran the same generator on 200 poses (the first 40 of them are exactly the poses above) and found the share
printed last, which sits inside the live interval. When you compare two grasp sets, compare their intervals, not
their point values.

Reaching the box is half of a pick. The other half is friction: the jaws squeeze, and friction has to carry the weight.
For a parallel gripper with normal forces $N_1$ and $N_2$ and friction coefficient $\\mu$, the heaviest box it can hold
is

$$m_{\\max} = \\frac{\\mu\\,(N_1 + N_2)}{g}.$$

The lesson's hold trial closes the SO-101 jaws on the box with a servo torque limit of 0.2 N m, lifts 5 cm and holds
for one second, all with contact physics in MuJoCo. The next cell runs it for a 0.1 kg box and a 0.4 kg box at
$\\mu = 0.3$ and films both.
"""),
    sim("pora", r'''
original_snapshot = h9.snapshot
h9.snapshot = lambda m, d: dict(original_snapshot(m, d), qpos=d.qpos.copy())   # keep the full state for the camera
trials = {mass: h9.hold_trial(mass, 0.3, frames=8) for mass in (0.1, 0.4)}
h9.snapshot = original_snapshot
for mass, trial in trials.items():
    print(f"{mass:.1f} kg: lifted {1e3 * trial['lift_m']:5.1f} mm, slipped {1e3 * trial['slip_m']:6.2f} mm during the "
          f"hold, jaw normal forces {np.round(trial['normal_end_N'], 2)} N, held: {m9.held(trial)}")

films = []
for mass, trial in trials.items():
    hold_model = h9.build_hold(mass, 0.3)
    hold_model.geom_rgba[hold_model.geom("box").id] = (0.09, 0.53, 0.45, 1.0)
    shots = [s["qpos"] for s in trial["snapshots"]]
    films.append([label(f, f"{mass:.1f} kg, mu 0.3, t = {s['t']:.2f} s") for f, s in
                  zip(film(hold_model, shots, (0.07, -0.21, 0.11), (0.01, 0.0, 0.06), 256, 240, fov=45),
                      trial["snapshots"])])
show_gif([render.side_by_side(a, b) for a, b in zip(*films)], fps=6)
'''),
    md("""
The light box rides up with the gripper and stays put. The heavy one is squeezed just as hard, but when the gripper
lifts, the jaws slide up along it and the box stays on the table: the friction force is capped at $\\mu N$, and the
weight of $0.4\\,\\text{kg}$ is more than that cap.
How heavy can the box get? The friction limit predicts it from the normal forces measured on a very light box, and a
bisection over the mass finds the heaviest box that the full simulation still holds. The two should agree to within
a few percent: the formula ignores the small torques and the jaw geometry that the simulation keeps.
"""),
    sim("pora", r'''
light = h9.hold_trial(0.02, 0.3)
limit = m9.friction_limit(light["normal_end_N"], 0.3)
heaviest = m9.heaviest(lambda mass: m9.held(h9.hold_trial(mass, 0.3)), 0.02, 1.0, tol=0.01)
rows = [dict(h9.hold_trial(mass, 0.3), held=None) for mass in (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6)]
print(f"friction limit mu (N1 + N2) / g = {limit:.3f} kg; heaviest box held in simulation (bisection) = {heaviest:.3f} kg"
      f"; ratio {heaviest / limit:.3f}")
ref = committed("lesson09_grasps")["hold"]["limits"]["0.3"]
print(f"the repository: friction limit {ref['closed_form_kg']:.3f} kg, heaviest {ref['heaviest_kg']:.3f} kg")
h9.plot_hold(rows, {"closed_form_kg": limit, "heaviest_kg": heaviest}, f"{TMP}/hold.png")
show(f"{TMP}/hold.png")
'''),
    md("""
The plot shows how far the box moved inside the gripper during lift and hold, on a log scale, against its mass. Below
the dotted friction limit it moves a few millimetres while the jaws settle; past it the box stays behind, and the
motion grows to the full 5 cm of the lift. The dash-dotted line is the bisection result, a few percent below the
formula, and both match the repository's run.

## 2. An RL environment is a fixed order of small terms

Reinforcement learning on a robot does not start with the network. It starts with the environment step, which runs
the same small pieces in the same order every time: turn the action into a command, step the physics a few times,
count the step, decide who ended (a task failure or a time-out), add up the weighted reward terms, reset the
environments that ended, and only then build the observation. The lesson writes this order in `env_step`, the way a
manager-based Isaac Lab environment does it, on a batch of cart-poles that runs in NumPy. Here is the function and the
order of calls that one step produces when one of six cart-poles has just left the track:
"""),
    sim("pora", r'''
import inspect

m10 = course.load("10")
h10 = course.sibling("10", "helpers")
print(inspect.getsource(m10.env_step).split('"""')[-1].strip("\n"))

env = h10.ToyEnv(num_envs=6, seed=3)
env.calls.clear()
env.state[2, 0] = 3.5                    # cart 2 stands outside the track (|x| > 3 m): it must end and reset
m10.env_step(env, np.zeros((6, 1)))
h10.plot_step_order(env.calls, f"{TMP}/order.png", "one control step: decimation 2, one cart-pole ends")
show(f"{TMP}/order.png")
'''),
    md("""
The reward of that step is computed after the physics and before the reset, so the cart-pole that just failed still
gets its penalty, and the observation comes after the reset, so the policy already sees the fresh start state. If
the reset ran before the rewards, the failed cart-pole would be scored on its fresh start state and the penalty for
failing would never arrive. Nothing would crash; the policy would just learn from the wrong numbers.

Now train a policy on this environment, live, on the CPU. `train_ppo` of the lesson is a small PPO of our own with the
hyper-parameters of the Isaac Lab cart-pole agent: 64 cart-poles, 16 steps each per iteration, an actor and a critic of
two 32-unit layers. The reward terms and weights are those of the Isaac Lab cart-pole task: alive (+1), terminating
(-2, when the cart leaves its 3 m track, the only ending besides the time-out), and small penalties on the pole angle
and the speeds; each term is multiplied by the step duration. 200 iterations take about a minute or less.

To see the policy act, a thin wrapper around `env_step` records the states of the 64 evaluation episodes that
`train_ppo` runs at the end; the wrapper changes nothing else.
"""),
    helper("pora", r'''
class Watch:
    """env_step and advantages of the lesson, plus a record of the evaluation episodes (ToyEnv with seed 7)."""

    def __init__(self, lesson):
        self.lesson, self.states, self.rewards, self.done = lesson, [], [], []

    def env_step(self, env, actions):
        if env.seed == 7:
            self.states.append(env.state.copy())
        out = self.lesson.env_step(env, actions)
        if env.seed == 7:
            self.rewards.append(out[1].copy())
            self.done.append(out[2] | out[3])
        return out

    def advantages(self, *args, **kwargs):
        return self.lesson.advantages(*args, **kwargs)

    def episodes(self):
        """Return and length of the first episode of each evaluation environment, and its states."""
        rewards, done, states = np.array(self.rewards), np.array(self.done), np.array(self.states)
        end = np.where(done.any(axis=0), done.argmax(axis=0), len(done) - 1)
        returns = np.array([rewards[:e + 1, i].sum() for i, e in enumerate(end)])
        return {"returns": returns, "lengths": end + 1, "states": states, "end": end}


CART_XML = """<mujoco><worldbody>
  <geom type="plane" size="12 12 0.1" rgba="0.8 0.8 0.8 1"/>
  <geom type="box" pos="0 0 1.2" size="3.2 0.02 0.02" rgba="0.35 0.35 0.38 1"/>
  <geom type="box" pos="-3.0 0 0.65" size="0.03 0.03 0.65" rgba="0.74 0.38 0.11 1"/>
  <geom type="box" pos="3.0 0 0.65" size="0.03 0.03 0.65" rgba="0.74 0.38 0.11 1"/>
  <body name="cart" pos="0 0 1.27"><joint name="x" type="slide" axis="1 0 0"/>
    <geom type="box" size="0.2 0.12 0.07" rgba="0.19 0.47 0.86 1"/>
    <body name="pole"><joint name="theta" type="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 0 0 1.0" size="0.03" rgba="0.75 0.32 0.51 1"/></body></body>
</worldbody></mujoco>"""                       # a drawing of the lesson's cart-pole: 1 m pole, posts at the track ends
CART = mujoco.MjModel.from_xml_string(CART_XML)


def cartpole_film(states, names, every=3, frames=100):
    """Side-by-side frames of one cart-pole episode per name: states (steps x 4) each, cut where it ended."""
    cam = render.MujocoCamera(CART, 300, 170, fov_deg=55, checker=0.5)
    columns = []
    for s, name in zip(states, names):
        idx = list(range(0, len(s), every))[:frames]
        idx += [idx[-1]] * (frames - len(idx))

        def one(i, s=s):
            data = mujoco.MjData(CART)
            data.qpos[:] = s[i, :2]
            mujoco.mj_forward(CART, data)
            return cam.render(data, (0.0, -6.4, 3.0), (0.0, 0.0, 1.0))
        columns.append([label(f, f"{name}, t = {i / 60:.1f} s") for i, f in zip(idx, POOL.map(one, idx))])
    return [render.side_by_side(*row) for row in zip(*columns)]


print("recorder ready")
'''),
    sim("pora", r'''
import torch
torch.set_num_threads(1)                 # the setting of the lesson's run.py, so the numbers match

watch_ppo = Watch(m10)
start_time = time.time()
ppo = h10.train_ppo(iterations=200, m=watch_ppo)
print(f"trained 200 PPO iterations in {time.time() - start_time:.0f} s")
trained = watch_ppo.episodes()
watch_random = Watch(m10)
h10.random_policy_return(m=watch_random)
random_eps = watch_random.episodes()

for name, eps in (("random actions", random_eps), ("trained PPO policy", trained)):
    mean, low, high = bootstrap_mean(eps["returns"])
    print(f"{name:19s} mean return over 64 episodes {mean:6.2f} (95 % bootstrap interval [{low:.2f}, {high:.2f}]), "
          f"mean length {eps['lengths'].mean():5.1f} of 300 steps")

curve = [p for p in ppo["curve"] if p["mean_return"] is not None]
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.2))
axes[0].plot([p["iteration"] for p in curve], [p["mean_return"] for p in curve], color=plots.COLORS["state"])
axes[0].set_xlabel("PPO iteration")
axes[0].set_ylabel("mean episode return")
axes[1].plot([p["iteration"] for p in curve], [p["mean_length"] for p in curve], color=plots.COLORS["state"])
axes[1].set_xlabel("PPO iteration")
axes[1].set_ylabel("mean episode length [steps]")
fig.tight_layout()
show(fig)
'''),
    md("""
The learning curves climb from short, negative episodes to the full 300 steps (5 s) with a positive return, and the
evaluation numbers above put an interval on it: over 64 test episodes the bootstrap intervals of the trained policy
and of random actions are far apart. Here is what that difference looks like. The GIF plays the first evaluation episode of each: same
start state, random actions on the left, the trained policy on the right.
"""),
    sim("pora", r'''
i = 0                                   # the first evaluation episode
gif = cartpole_film([random_eps["states"][:random_eps["end"][i] + 1, i], trained["states"][:trained["end"][i] + 1, i]],
                    ["random actions", "trained PPO"])
show_gif(gif, fps=20)
'''),
    md("""
Now the trap. Suppose someone thinks of the alive term as a cost of time and gives it the weight -1 instead of +1.
Nothing crashes, the code runs, PPO optimizes faithfully. But each step alive now costs as much as it used to pay,
while leaving the track costs a one-off penalty worth two such steps: balancing for the full 300 steps would cost far
more than quitting, so the cheapest thing to do is to leave as fast as possible. Train again with that single weight
changed:
"""),
    sim("pora", r'''
watch_bad = Watch(m10)
start_time = time.time()
ppo_bad = h10.train_ppo(weights={"alive": -1.0}, iterations=200, m=watch_bad)
print(f"trained 200 PPO iterations with alive = -1 in {time.time() - start_time:.0f} s")
bad = watch_bad.episodes()
mean, low, high = bootstrap_mean(bad["lengths"])
print(f"alive = -1: mean episode length {mean:.1f} steps (95 % bootstrap interval [{low:.1f}, {high:.1f}]), "
      f"mean return {bad['returns'].mean():.2f}")
ref = committed("lesson10_rl_environment")["extension"]["ppo"]
print(f"the repository: reference weights {ref['reference']}, alive = -1 {ref['alive_minus_one']} (PyTorch {ref['torch']})")
print(f"this notebook:  reference weights {ppo['eval']}, alive = -1 {ppo_bad['eval']} (PyTorch {torch.__version__})")
j = int(np.argmin(np.abs(bad["lengths"] - np.median(bad["lengths"]))))      # an episode of typical length
print(f"the GIF shows evaluation episode {j}: {bad['lengths'][j]} steps with alive = -1, "
      f"{trained['lengths'][j]} steps with alive = +1")
gif = cartpole_film([trained["states"][:trained["end"][j] + 1, j], bad["states"][:bad["end"][j] + 1, j]],
                    ["alive = +1", "alive = -1"], frames=60)
show_gif(gif, fps=20)
'''),
    md("""
Same start, same network, same optimizer: on the left the policy trained with alive = +1 balances, on the right the
policy trained with alive = -1 drives the cart past the end of the track on purpose, within about a second (the
environment runs 60 control steps per second). Its episodes last a small fraction of the 300 steps, and the interval
of the mean length is narrow. The policy did exactly what the reward asked.

The live returns differ slightly from the repository's (the cell prints both): the repository trained with the CUDA
build of PyTorch, this notebook with the CPU build, and the appendix lists those keys as a known difference. The
behavior does not change: one policy balances until the time-out in almost every episode, the other quits early.

The same mistake hides in larger tasks. The lesson writes a reward ledger for four scripted episodes of the SO-101 vial
task with the teacher weights of the course: place the vial, hover with it near the goal until the time-out, drop it,
or stay idle. Each bar splits the episode return into its terms. With the course weights placing pays most. Raise the
weight of the `held_goal` term 20 % above its break-even value and hovering until the time-out pays more than
finishing the task.
"""),
    sim("pora", r'''
b = h10.so101_behaviors()
w = dict(h10.SO101_WEIGHTS)
default = {k: m10.ledger(v, w, h10.SO101_STEP_DT) for k, v in b.items()}
w_star = m10.break_even_weight(b["place"], b["hover"], w, "held_goal", h10.SO101_STEP_DT)
raised = {k: m10.ledger(v, dict(w, held_goal=round(1.2 * w_star, 3)), h10.SO101_STEP_DT) for k, v in b.items()}
print(f"break-even weight of held_goal: {w_star:.4f} (course weight {w['held_goal']})")
print("returns with the course weights:", {k: round(v["total"], 2) for k, v in default.items()})
print("returns with held_goal raised:  ", {k: round(v["total"], 2) for k, v in raised.items()})
h10.plot_ledger(default, f"{TMP}/ledger.png", "SO-101 vial task, course weights: return of four scripted episodes")
h10.plot_ledger(raised, f"{TMP}/ledger_raised.png", f"held_goal weight {round(1.2 * w_star, 3)}: hovering pays more")
show(f"{TMP}/ledger.png")
show(f"{TMP}/ledger_raised.png")
'''),
    md("""
A ledger like this costs nothing to compute and catches a reward that pays for the wrong behavior before a single GPU
hour goes into training.

## 3. A task is a contract

The vial task of the course drives the SO-101 with relative joint targets: each action moves the target a little away
from the measured joint position, `target = q_measured + scale * action`. It sounds harmless, and it means that an
action of zero is not "hold still". The servo's spring pulls towards a target that follows the joint wherever it goes,
so gravity wins and only damping and friction slow the fall. With absolute targets, `target = q_default +
scale * action`, zero action holds the arm, and gravity only bends each joint by its bias torque divided by the servo
stiffness. The lesson writes both closed forms:

$$\\dot q_{\\text{drift}} = -\\operatorname{sign}(b)\\,\\frac{\\max(|b| - f, 0)}{k_v + d}, \\qquad
\\Delta q_{\\text{sag}} = -\\frac{b}{k_p},$$

with $b$ the gravity torque, $f$ the friction loss, $k_v$ and $d$ the servo and joint damping and $k_p$ the servo
stiffness, all read from the Menagerie model. The next cell runs two seconds of zero action both ways and films
them from the side.
"""),
    sim("pora", r'''
m11 = course.load("11")
h11 = course.sibling("11", "helpers")
arm11 = h11.load_model()
tab = h11.actuator_table(arm11)
runs = {mode: h11.rollout(arm11, m11.joint_targets, seconds=2.0, relative=(mode == "relative"))
        for mode in ("relative", "absolute")}
speed = h11.measured_speed(runs["relative"], 0.5)
closed = m11.drift_speed(h11.gravity_bias(arm11, runs["relative"]["q"][int(0.5 / h11.PHYSICS_DT)]), tab["kv"],
                         tab["damping"], tab["frictionloss"])
print(f"shoulder_lift drift speed at 0.5 s: measured {speed[1]:.4f} rad/s, closed form {closed[1]:.4f} rad/s")
sag = m11.sag(h11.gravity_bias(arm11, np.zeros(6)), tab["kp"])
offset = runs["absolute"]["q"][int(1.0 / h11.PHYSICS_DT)] - runs["absolute"]["q"][0]
print(f"shoulder_lift sag after 1 s with absolute targets: measured {1e3 * offset[1]:.3f} mrad, "
      f"closed form {1e3 * sag[1]:.3f} mrad")
for mode, run in runs.items():
    print(f"{mode:8s} targets, joint change after 2 s [deg]: {np.round(np.degrees(run['q'][-1] - run['q'][0]), 2)}")
ref = committed("lesson11_so101_task")["zero_action"]["relative"]
print(f"the repository (1 s run): drift speed {ref['speed_measured'][1]:.4f} rad/s measured, "
      f"{ref['speed_closed_form'][1]:.4f} rad/s closed form")

floor_model = mujoco.MjModel.from_xml_path(str(h11.MENAGERIE / "scene.xml"))
films = {mode: film(floor_model, list(run["q"][::6]), (0.22, -0.62, 0.22), (0.17, 0.0, 0.12), 256, 200, fov=45)
         for mode, run in runs.items()}
show_gif([render.side_by_side(label(a, f"relative targets, t = {6 * k / 120:.2f} s"), label(b, "absolute targets"))
          for k, (a, b) in enumerate(zip(films["relative"], films["absolute"]))], fps=20)
'''),
    md("""
Under relative targets the arm sinks steadily, shoulder and elbow first, and the measured speed matches the closed form
to the third decimal. Under absolute targets it stays where it is: the sag is a fraction of a milliradian, invisible
in the GIF and again equal to $-b/k_p$. A policy trained with one convention and deployed with the other would spend
its first actions fighting gravity it never saw.

The second clause of the contract is the observation. A policy reads one flat vector, here 18 numbers: six joint
positions, six joint velocities and the six previous actions, in that order. The shapes do not say which block is
which. The next cell trains nothing; it takes a scripted policy that drives the arm to a goal pose, reading joint
positions from the first block of the vector, and deploys it twice: once with the training layout and once with the
position and velocity blocks swapped on the robot side.
"""),
    sim("pora", r'''
goal = np.array([0.4, -0.6, 0.5, 0.8, 0.3, 0.2])
train_layout = m11.layout(h11.ARM04_POLICY)
swapped = m11.layout([("joint_vel", 6), ("joint_pos", 6), ("previous_action", 6)])
print("training layout:", train_layout)
print("deployed layout:", swapped)
final = {}
shots = []
for name, lay in (("same layout", train_layout), ("swapped blocks", swapped)):
    policy = h11.deploy(m11, h11.reach_policy(m11.slice_back, train_layout, goal), lay)
    run = h11.rollout(arm11, m11.joint_targets, policy=policy, seconds=3.0)
    final[name] = float(np.degrees(np.abs(run["q"][-1, :5] - goal[:5]).max()))
    shots.append(run["q"][-1])
    print(f"{name:14s}: largest arm joint error after 3 s = {final[name]:.2f} deg")
ref = committed("lesson11_so101_task")["observation"]["swap"]["final_error_deg"]
print(f"the repository: same {ref['same']:.2f} deg, swapped {ref['swapped']:.2f} deg")
stills = film(floor_model, [goal] + shots, (0.55, -0.45, 0.35), (0.05, 0.0, 0.12), 256, 200)
show(render.side_by_side(label(stills[0], "goal pose"), label(stills[1], "same layout"),
                         label(stills[2], "swapped blocks")))
'''),
    md("""
With the training layout the arm ends within a fraction of a degree of the goal. With two blocks swapped the vector has
the same length, nothing raises an error, and the arm ends more than a hundred degrees away, because the policy reads
joint velocities as if they were positions. A shape check cannot catch this; only a check of names and order can.

The last clause is how success is counted. The course reports its trained teacher policy at 1020 successes in 1024
episodes and its student policy at 1014 in 1024. A sim-to-real exercise expects a simulation-only policy to succeed
in 50 to 70 % of short runs; over ten episodes that is 5 to 7 successes. Each count gets a 95 % Wilson interval, and
Fisher's exact test asks whether two counts could come from the same success rate:
"""),
    sim("pora", r'''
bs = h11.benchmark_stats()
rows = []
for name, (s, n) in list(h11.EVALUATIONS.items()) + [("a 10-episode run", (5, 10)), ("another 10-episode run", (7, 10)),
                                                    ("our pick share (part 1)", (int(round(share[5] * 40)), 40))]:
    low, high = bs.wilson_interval(s, n)
    rows.append({"successes": s, "episodes": n, "rate": s / n, "low": low, "high": high, "label": f"{name}: {s} of {n}"})
    print(f"{name:26s} {s:4d} of {n:4d} = {s / n:.3f}, 95 % Wilson interval [{low:.3f}, {high:.3f}]")
print(f"Fisher p, teacher 1020/1024 vs student 1014/1024: {m11.fisher_p(1020, 1024, 1014, 1024):.3f}")
print(f"Fisher p, 7/10 vs 5/10: {m11.fisher_p(7, 10, 5, 10):.3f}")
print(f"episodes per policy needed to tell 50 % from 70 % (80 % power): {bs.trials_needed(0.5, 0.7)}")
h11.plot_intervals(rows, f"{TMP}/intervals.png")
show(f"{TMP}/intervals.png")
'''),
    md("""
The teacher and the student look different at 99.6 % against 99.0 %, but their intervals overlap and Fisher's p is far
above 0.05: from these counts you cannot say the student is worse. Seven of ten against five of ten is no evidence
either; telling a 50 % policy from a 70 % policy reliably takes about a hundred episodes each. Our own pick share from
part 1 sits in the same picture, with an interval as wide as forty samples allow.

## What we saw

A stored grasp became a joint-space motion only after two transforms and an inverse kinematics that respects the
five-joint arm, and a set of grasps picked more boxes than a single one. Friction on the squeezed jaws decided the
heaviest box, and a one-line formula predicted the simulation within a few percent. A small PPO learned to balance a cart-pole
in about a minute on a CPU, and the same code learned to fail on purpose after one reward weight changed sign. Zero
action under relative targets let the SO-101 sink under gravity, a swapped observation block sent it more than a
hundred degrees off, and every success rate came with its interval.

Things to try: change the grasp index in the pick cell, the box mass in the hold cell, or the weights passed to
`train_ppo` (for example `{"terminating": 0.0}`), and rerun the cells below the change. The appendix that follows runs
the complete `run.py` and test suite of each lesson and compares every number with the repository.
"""),
]
