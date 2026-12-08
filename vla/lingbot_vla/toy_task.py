"""A toy two-arm task with the inputs of LingBot-VLA: three camera images, one sentence, the state of two arms.

The table goes from 0 to 1 in x and y. A red bell and a blue bell stand on pedestals of height h between 0 and 1.
Each arm has a hand with a position (x, y, z) and a gripper (1 open, 0 closed). The sentence names one arm and
one bell. The expert moves the named hand towards the top of the bell at a fixed speed, then closes its gripper.
The other arm holds still, as in the RoboTwin click_bell demonstrations. The expert reads only the current state
and the goal, so it gives a correct chunk from any state: training adds noise to the state (as DART does), and the
closed loop can recover from errors.

Three cameras, as in the robotwin robot config (configs/robot_configs/robotwin.yaml): a top camera and one camera on
each wrist. Each image has 12 x 12 pixels and 3 channels (red bell, blue bell, hands). The top camera sees a higher
bell as a larger disk: the image holds the height only through the size. The wrist camera shows the table near
its hand, with more pixels for each table unit. The true height map of each view is the teacher of the depth
experiment.

The action is the next H hand targets (absolute, subtract_state False) in the unified action space of the lesson:
joint groups {'arm.position': 6, 'effector.position': 2}, padded to 10 numbers (mechanisms.pack_unified).
"""

from __future__ import annotations

import dataclasses

import numpy as np

from vla.lingbot_vla import mechanisms as mech

VOCAB = ("<pad>", "press", "the", "red", "blue", "bell", "with", "left", "right", "arm", "use", "to", "hand", "tap")
TEMPLATES = (
    ("press", "the", "{color}", "bell", "with", "the", "{arm}", "arm"),
    ("use", "the", "{arm}", "hand", "to", "tap", "{color}"),
    ("{arm}", "arm", "press", "{color}", "bell"),
)
ARMS = ("left", "right")
COLORS = ("red", "blue")
MAX_PROMPT = 8
IMAGE = 12            # pixels of each camera image
WRIST_WINDOW = 0.45   # table units seen by a wrist camera
EPISODE = 24          # steps of one episode
SPEED = 0.08          # table units of hand motion in one step
CLOSE_RADIUS = 0.04   # the expert closes the gripper within this distance of the goal
CLOSE_RATE = 1 / 3    # gripper change in one step
HORIZON = 12          # action chunk H
JOINTS = {"arm.position": 6, "effector.position": 2}
MAX_DIM = 10
SUCCESS_RADIUS = 0.07
BELL_RADIUS = 0.06
HEIGHT_GAIN = 1.2     # radius in the top view: BELL_RADIUS * (1 + HEIGHT_GAIN * h)
STATE_NOISE = 0.06    # standard deviation of the noise on the hand position of half the training samples


def tokenize(words) -> tuple[np.ndarray, np.ndarray]:
    """Words -> ids [MAX_PROMPT] and mask, padded on the right (as prepare_language, transform.py:267-273)."""
    ids = np.zeros(MAX_PROMPT, dtype=np.int64)
    mask = np.zeros(MAX_PROMPT, dtype=bool)
    for i, word in enumerate(list(words)[:MAX_PROMPT]):
        ids[i], mask[i] = VOCAB.index(word), True
    return ids, mask


def sentence(arm: int, color: int, template: int) -> tuple[str, ...]:
    return tuple(w.format(arm=ARMS[arm], color=COLORS[color]) for w in TEMPLATES[template])


@dataclasses.dataclass
class Scenes:
    """N scenes. Positions in table units. hands [N, 2, 3]: index 0 left, 1 right."""
    bells: np.ndarray      # [N, 2, 2]  x, y of red and blue
    heights: np.ndarray    # [N, 2]
    hands: np.ndarray      # [N, 2, 3]  start of the hands
    arm: np.ndarray        # [N] 0 left, 1 right
    color: np.ndarray      # [N] 0 red, 1 blue
    template: np.ndarray   # [N]

    def __len__(self):
        return self.bells.shape[0]

    def subset(self, index) -> "Scenes":
        return Scenes(*(getattr(self, f.name)[index] for f in dataclasses.fields(self)))

    def goal(self) -> np.ndarray:
        """Top of the named bell [N, 3]."""
        n = np.arange(len(self))
        return np.concatenate([self.bells[n, self.color], self.heights[n, self.color, None]], axis=1)


def make_scenes(count: int, rng: np.random.Generator) -> Scenes:
    """Bells in the middle band, the left hand on the left, the right hand on the right."""
    bells = np.empty((count, 2, 2))
    todo = np.arange(count)
    while todo.size:
        bells[todo] = rng.uniform([0.2, 0.45], [0.8, 0.85], size=(todo.size, 2, 2))
        close = np.linalg.norm(bells[todo, 0] - bells[todo, 1], axis=1) < 0.3
        todo = todo[close]
    heights = rng.uniform(0.0, 1.0, size=(count, 2))
    hands = np.empty((count, 2, 3))
    hands[:, 0, :2] = rng.uniform([0.05, 0.05], [0.35, 0.3], size=(count, 2))
    hands[:, 1, :2] = rng.uniform([0.65, 0.05], [0.95, 0.3], size=(count, 2))
    hands[:, :, 2] = 1.0
    return Scenes(bells, heights, hands, rng.integers(0, 2, count), rng.integers(0, 2, count),
                  rng.integers(0, len(TEMPLATES), count))


def expert(hands: np.ndarray, grip: np.ndarray, scenes: Scenes, steps: int) -> tuple[np.ndarray, np.ndarray]:
    """The next `steps` targets of the expert from the state (hands [N, 2, 3], grip [N, 2]).

    The named hand moves towards the goal by at most SPEED. Within CLOSE_RADIUS of the goal its gripper closes by
    CLOSE_RATE per step. The other hand and gripper hold. Returns hands [N, steps, 2, 3] and grip [N, steps, 2].
    """
    n = np.arange(len(scenes))
    goal = scenes.goal()
    hands, grip = hands.copy(), grip.copy()
    out_h, out_g = [], []
    for _ in range(steps):
        d = goal - hands[n, scenes.arm]
        dist = np.linalg.norm(d, axis=1, keepdims=True)
        near = dist[:, 0] <= CLOSE_RADIUS
        move = np.where(dist <= SPEED, d, d / np.maximum(dist, 1e-12) * SPEED)
        hands[n, scenes.arm] += move
        grip[n, scenes.arm] = np.where(near, np.maximum(grip[n, scenes.arm] - CLOSE_RATE, 0.0), grip[n, scenes.arm])
        out_h.append(hands.copy())
        out_g.append(grip.copy())
    return np.stack(out_h, 1), np.stack(out_g, 1)


def episodes(scenes: Scenes) -> dict:
    """The demonstrations: hand positions [N, T+1, 2, 3] and grippers [N, T+1, 2] at the steps 0..T."""
    start_g = np.ones((len(scenes), 2))
    h, g = expert(scenes.hands, start_g, scenes, EPISODE)
    return {"hands": np.concatenate([scenes.hands[:, None], h], 1), "grip": np.concatenate([start_g[:, None], g], 1)}


def state_vector(hands: np.ndarray, grip: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """[..., 2, 3] and [..., 2] -> the unified vector [..., 10] and its joint mask (8 real numbers)."""
    return mech.pack_unified({"arm.position": hands.reshape(*hands.shape[:-2], 6), "effector.position": grip},
                             JOINTS, MAX_DIM)


def from_vector(vector: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The unified vector [..., 10] -> hands [..., 2, 3] and grippers [..., 2]."""
    mask = state_vector(np.zeros((2, 3)), np.zeros(2))[1]
    parts = mech.unpack_unified(vector, mask, JOINTS)
    return parts["arm.position"].reshape(*vector.shape[:-1], 2, 3), parts["effector.position"]


def render(bells: np.ndarray, heights: np.ndarray, hands: np.ndarray, size: int = IMAGE) -> dict:
    """Three views [N, 3, size, size] in [-1, 1] and their height maps [N, size, size] in [0, 1].

    Top view: the whole table; a bell of height h is a disk of radius BELL_RADIUS (1 + HEIGHT_GAIN h). Wrist views:
    a window of WRIST_WINDOW table units centered at the hand. Channel 0 red bell, 1 blue bell, 2 hands.
    """
    n = bells.shape[0]
    centers = (np.arange(size) + 0.5) / size

    def draw(x0, y0, span):
        gx = x0[:, None, None] + (centers[None, None, :] - 0.5) * span[:, None, None]
        gy = y0[:, None, None] + (centers[None, :, None] - 0.5) * span[:, None, None]
        image = np.zeros((n, 3, size, size))
        height = np.zeros((n, size, size))
        for c in range(2):
            radius = BELL_RADIUS * (1.0 + HEIGHT_GAIN * heights[:, c])
            d2 = (gx - bells[:, c, 0, None, None]) ** 2 + (gy - bells[:, c, 1, None, None]) ** 2
            disk = 1.0 / (1.0 + np.exp((np.sqrt(d2) - radius[:, None, None]) / 0.012))   # soft edge
            image[:, c] = disk
            height = np.maximum(height, disk * heights[:, c, None, None])
        for a in range(2):
            d2 = (gx - hands[:, a, 0, None, None]) ** 2 + (gy - hands[:, a, 1, None, None]) ** 2
            image[:, 2] = np.maximum(image[:, 2], np.exp(-d2 / (2 * 0.035**2)) * (0.5 + 0.5 * a))
        return 2.0 * image - 1.0, height

    full = np.full(n, 0.5)
    top, top_h = draw(full, full, np.ones(n))
    left, left_h = draw(hands[:, 0, 0], hands[:, 0, 1], np.full(n, WRIST_WINDOW))
    right, right_h = draw(hands[:, 1, 0], hands[:, 1, 1], np.full(n, WRIST_WINDOW))
    return {"images": np.stack([top, left, right], axis=1).astype(np.float32),
            "heights": np.stack([top_h, left_h, right_h], axis=1).astype(np.float32)}


def depth_teacher(heights: np.ndarray, grid: int = 6) -> np.ndarray:
    """The depth tokens of the toy: the height map of each view, pooled to grid x grid values.

    [N, 3, S, S] -> [N, 3, grid * grid, 1]. LingBot uses 256 tokens of 1024 numbers from LingBot-Depth for each view.
    """
    n, v, s, _ = heights.shape
    k = s // grid
    pooled = heights.reshape(n, v, grid, k, grid, k).mean(axis=(3, 5))
    return pooled.reshape(n, v, grid * grid, 1).astype(np.float32)


def batch_at(scenes: Scenes, demo: dict, frame: np.ndarray, color=None, arm=None, noise: float = 0.0,
             rng: np.random.Generator | None = None) -> dict:
    """Model inputs at the frame of each scene, and the expert chunk from that state.

    noise > 0 moves the named hand by Gaussian noise of that standard deviation in half of the scenes (DART-style
    noise injection); the chunk is the expert chunk from the moved state. color and arm change only the words.
    """
    n = len(scenes)
    idx = np.arange(n)
    hands = demo["hands"][idx, frame].copy()
    grip = demo["grip"][idx, frame].copy()
    if noise > 0:
        moved = rng.random(n) < 0.5
        hands[idx[moved], scenes.arm[moved]] += rng.normal(0.0, noise, size=(int(moved.sum()), 3))
    view = render(scenes.bells, scenes.heights, hands)
    arm = scenes.arm if arm is None else np.broadcast_to(arm, (n,))
    color = scenes.color if color is None else np.broadcast_to(color, (n,))
    words = [tokenize(sentence(a, c, t)) for a, c, t in zip(arm, color, scenes.template)]
    future_h, future_g = expert(hands, grip, scenes, HORIZON)
    chunk, _ = state_vector(future_h, future_g)
    state, joint_mask = state_vector(hands, grip)
    return {"images": view["images"], "img_masks": np.ones((n, 3), dtype=bool),
            "lang_tokens": np.stack([w[0] for w in words]), "lang_masks": np.stack([w[1] for w in words]),
            "state": state.astype(np.float32), "actions": chunk.astype(np.float32),
            "joint_mask": np.broadcast_to(joint_mask, (n, MAX_DIM)).copy(),
            "depth": depth_teacher(view["heights"])}


@dataclasses.dataclass(frozen=True)
class Stats:
    """bounds_99 statistics of the state and the actions (assets/norm_stats/*.json has q01 and q99)."""
    q01: np.ndarray
    q99: np.ndarray

    def norm(self, x):
        return mech.normalize(x, {"q01": self.q01, "q99": self.q99}, "bounds_99").astype(np.float32)

    def unnorm(self, x):
        return mech.unnormalize(x, {"q01": self.q01, "q99": self.q99}, "bounds_99")


def fit_stats(rng: np.random.Generator, count: int = 4000) -> Stats:
    s = make_scenes(count, rng)
    d = episodes(s)
    vec, mask = state_vector(d["hands"], d["grip"])
    vec = vec.reshape(-1, MAX_DIM)
    q01 = np.quantile(vec, 0.01, axis=0)
    q99 = np.quantile(vec, 0.99, axis=0)
    q01[~mask], q99[~mask] = -1.0, 1.0          # padding stays 0 after normalization
    return Stats(q01, q99)


def normalized(batch: dict, stats: Stats) -> dict:
    out = dict(batch)
    out["state"] = stats.norm(batch["state"])
    out["actions"] = stats.norm(batch["actions"])
    return out


def open_loop(pred: np.ndarray, truth: np.ndarray, joint_mask: np.ndarray) -> dict:
    """Open-loop error of chunks in robot units [N, H, 10]: mean absolute error over the real numbers."""
    d = np.abs(np.asarray(pred) - np.asarray(truth))
    keep = np.broadcast_to(np.asarray(joint_mask, bool).reshape(-1, 1, d.shape[-1]), d.shape)
    return {"mae": float(d[keep].mean())}


def rollout(policy, scenes: Scenes, execute: int, push_step: int | None = None, push=(0.15, 0.0)) -> dict:
    """Closed loop. The hands follow the commanded targets exactly. The policy runs every `execute` steps.

    policy(batch) gets the inputs of batch_at (robot units) and returns chunks [N, H, 10] in robot units.
    At `push_step` the named bell slides by `push`. Success: the named hand ends within SUCCESS_RADIUS of the bell
    top with its gripper closed (below 0.5). The drift of the other hand is reported, not judged.
    """
    n = len(scenes)
    scenes = Scenes(scenes.bells.copy(), scenes.heights.copy(), scenes.hands.copy(), scenes.arm, scenes.color,
                    scenes.template)
    hands = scenes.hands.copy()
    grip = np.ones((n, 2))
    calls, plan, used = 0, None, execute
    for step in range(EPISODE):
        if push_step is not None and step == push_step:
            scenes.bells[np.arange(n), scenes.color] += np.asarray(push)
        if used >= execute or plan is None:
            demo = {"hands": hands[:, None].repeat(EPISODE + 1, axis=1), "grip": grip[:, None].repeat(EPISODE + 1, 1)}
            batch = batch_at(scenes, demo, np.zeros(n, dtype=int))
            plan, used = policy(batch), 0
            calls += 1
        hands, grip = from_vector(plan[:, used])
        used += 1
    idx = np.arange(n)
    goal = scenes.goal()
    end = hands[idx, scenes.arm]
    other = np.linalg.norm(hands[idx, 1 - scenes.arm] - scenes.hands[idx, 1 - scenes.arm], axis=1)
    error = np.linalg.norm(end - goal, axis=1)
    success = (error < SUCCESS_RADIUS) & (grip[idx, scenes.arm] < 0.5)
    return {"success_rate": float(success.mean()), "end_error_mean": float(error.mean()),
            "z_error_mean": float(np.abs(end[:, 2] - goal[:, 2]).mean()), "calls": calls,
            "other_hand_moved_mean": float(other.mean())}
