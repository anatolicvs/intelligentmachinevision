"""A toy task with the inputs of a VLA: a picture, a sentence, a state. The output is an action chunk.

The scene is a square table from 0 to 1. It holds a red block, a green block and the hand.
The sentence names one block. The right answer is a chunk of 8 position steps that brings the
hand to that block on a curved path. The curve bends left or right, both are right. So one
observation has two different good chunks, as real demonstrations often have.
"""

from __future__ import annotations

import dataclasses

import numpy as np

VOCAB = ("<pad>", "reach", "go", "to", "the", "red", "green", "block")
TEMPLATES = (("reach", "{color}"), ("go", "to", "{color}"), ("go", "to", "the", "{color}", "block"))
COLORS = ("red", "green")
MAX_PROMPT = 5
IMAGE_SIZE = 16
HORIZON = 8
BEND = 0.35           # largest side offset of the path, as a part of the distance to the block
MIN_DISTANCE = 0.25   # between hand, red block and green block
SUCCESS_RADIUS = 0.08


def tokenize(words) -> tuple[np.ndarray, np.ndarray]:
    """Words -> token ids [MAX_PROMPT] and mask. The same job as `TokenizePrompt` of openpi, with 8 words."""
    ids = np.zeros(MAX_PROMPT, dtype=np.int64)
    mask = np.zeros(MAX_PROMPT, dtype=bool)
    for i, word in enumerate(words):
        ids[i], mask[i] = VOCAB.index(word), True
    return ids, mask


def prompt_for(color: str, template: int) -> tuple[str, ...]:
    return tuple(word.format(color=color) for word in TEMPLATES[template])


def minimum_jerk(tau: np.ndarray) -> np.ndarray:
    return 10 * tau**3 - 15 * tau**4 + 6 * tau**5


def path_points(start: np.ndarray, goal: np.ndarray, side: np.ndarray, count: int = HORIZON) -> np.ndarray:
    """Points [N, count + 1, 2] of the curved path from `start` to `goal`. `side` is +1 or -1."""
    tau = minimum_jerk(np.linspace(0.0, 1.0, count + 1))[None, :, None]
    line = goal - start
    normal = np.stack([-line[:, 1], line[:, 0]], axis=1)  # same length as the line
    return start[:, None] + line[:, None] * tau + BEND * side[:, None, None] * normal[:, None] * np.sin(np.pi * tau)


def render(hand: np.ndarray, red: np.ndarray, green: np.ndarray, size: int = IMAGE_SIZE) -> np.ndarray:
    """Images [N, 3, size, size] in [-1, 1]. Channel 0 shows the red block, 1 the green block, 2 the hand."""
    centers = (np.arange(size) + 0.5) / size
    grid_x, grid_y = np.meshgrid(centers, centers, indexing="xy")
    image = np.empty((hand.shape[0], 3, size, size), dtype=np.float32)
    for channel, point in enumerate((red, green, hand)):
        squared = (grid_x[None] - point[:, 0, None, None]) ** 2 + (grid_y[None] - point[:, 1, None, None]) ** 2
        image[:, channel] = 2.0 * np.exp(-squared / (2 * (1.0 / size) ** 2)) - 1.0
    return image


@dataclasses.dataclass(frozen=True)
class ActionStats:
    """Mean and standard deviation of the actions. The same job as the norm_stats.json of an openpi checkpoint."""
    mean: np.ndarray
    std: np.ndarray

    def normalize(self, actions):
        return (actions - self.mean) / (self.std + 1e-6)

    def unnormalize(self, actions):
        return actions * (self.std + 1e-6) + self.mean


def scenes(count: int, rng: np.random.Generator) -> dict:
    """`count` random scenes with their prompts and their demonstration chunks, in table units."""
    points = np.empty((count, 3, 2))
    todo = np.arange(count)
    while todo.size:  # draw again where two things are too close
        points[todo] = rng.uniform(0.12, 0.88, size=(todo.size, 3, 2))
        gaps = np.stack([np.linalg.norm(points[todo, a] - points[todo, b], axis=1) for a, b in ((0, 1), (0, 2), (1, 2))])
        todo = todo[gaps.min(axis=0) < MIN_DISTANCE]
    hand, red, green = points[:, 0], points[:, 1], points[:, 2]
    color = rng.integers(0, 2, size=count)
    template = rng.integers(0, len(TEMPLATES), size=count)
    side = rng.choice([-1.0, 1.0], size=count)
    goal = np.where(color[:, None] == 0, red, green)
    other = np.where(color[:, None] == 0, green, red)
    actions = np.diff(path_points(hand, goal, side), axis=1)
    return {"hand": hand, "red": red, "green": green, "color": color, "template": template, "side": side,
            "goal": goal, "other": other, "actions": actions}


def fit_stats(rng: np.random.Generator, count: int = 20000) -> ActionStats:
    actions = scenes(count, rng)["actions"].reshape(-1, 2)
    return ActionStats(actions.mean(axis=0), actions.std(axis=0))


def model_inputs(scene: dict, *, color=None, empty_prompt: bool = False, black_image: bool = False, state=None) -> dict:
    """NumPy arrays for the model. The options change one input and leave the others as they are."""
    count = scene["hand"].shape[0]
    color = scene["color"] if color is None else color
    prompts = [tokenize(() if empty_prompt else prompt_for(COLORS[c], t)) for c, t in zip(color, scene["template"])]
    image = render(scene["hand"], scene["red"], scene["green"])
    if black_image:
        image = np.full_like(image, -1.0)
    state = scene["hand"] if state is None else state
    return {"image": image, "prompt": np.stack([p[0] for p in prompts]), "prompt_mask": np.stack([p[1] for p in prompts]),
            "state": ((state - 0.5) * 2.0).astype(np.float32), "count": count}


def judge(scene: dict, actions: np.ndarray) -> dict:
    """What a chunk of table-unit actions [N, H, 2] does: where it ends and on which side it bends."""
    points = scene["hand"][:, None] + np.cumsum(actions, axis=1)
    end = points[:, -1]
    line = scene["goal"] - scene["hand"]
    normal = np.stack([-line[:, 1], line[:, 0]], axis=1)
    length_squared = np.sum(line**2, axis=1)
    middle = points[:, actions.shape[1] // 2 - 1]
    offset = np.sum((middle - scene["hand"] - 0.5 * line) * normal, axis=1) / length_squared  # +-BEND for a demo
    return {"error": np.linalg.norm(end - scene["goal"], axis=1),
            "error_other": np.linalg.norm(end - scene["other"], axis=1),
            "bend": offset / BEND}
