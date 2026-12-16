"""A multi-turn text task for an LLM agent with a verifiable reward: walk a robot to a goal cell (ours, Apache-2.0).

Each turn the agent reads its position and the goal, and replies with one move. The environment applies the
move and answers with the new position. The episode ends at the goal (reward 1), after an invalid reply
(reward 0) or when no steps remain (reward 0). The step budget is the shortest path plus a small slack, so most
wrong moves cost the episode. A program checks the reward: no judge model and no reward model.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

MOVES = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}


def system_prompt(size: int) -> str:
    last = size - 1
    return (
        f"You move a robot on a {size} by {size} grid. Rows go from 0 at the top to {last} at the bottom. "
        f"Columns go from 0 on the left to {last} on the right. "
        "up: row minus 1. down: row plus 1. left: column minus 1. right: column plus 1. "
        "Reach the goal cell. Reply with one word only: up, down, left or right."
    )


def observation(pos, goal, steps_left: int, bumped: bool = False) -> str:
    text = f"Robot at row {pos[0]}, column {pos[1]}. Goal at row {goal[0]}, column {goal[1]}. Steps remaining: {steps_left}."
    return ("The robot hit the border and did not move. " + text) if bumped else text


def parse_move(reply: str) -> str | None:
    """The move of a reply, or None. Accepted: one of the four words, any case, an optional final period."""
    word = reply.strip().lower().rstrip(".")
    return word if word in MOVES else None


def manhattan(a, b) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


@dataclass
class GridEpisode:
    """The state of one episode. `step` applies one reply and returns the next observation or None at the end."""

    size: int
    start: tuple
    goal: tuple
    slack: int = 2
    pos: tuple = field(init=False)
    steps_left: int = field(init=False)
    done: bool = field(init=False, default=False)
    success: bool = field(init=False, default=False)
    invalid: bool = field(init=False, default=False)
    turns: int = field(init=False, default=0)

    def __post_init__(self):
        self.pos = tuple(self.start)
        self.steps_left = manhattan(self.start, self.goal) + self.slack

    def first_observation(self) -> str:
        return observation(self.pos, self.goal, self.steps_left)

    def step(self, reply: str) -> str | None:
        assert not self.done
        self.turns += 1
        move = parse_move(reply)
        if move is None:
            self.done, self.invalid = True, True
            return None
        dr, dc = MOVES[move]
        r, c = self.pos[0] + dr, self.pos[1] + dc
        bumped = not (0 <= r < self.size and 0 <= c < self.size)
        if not bumped:
            self.pos = (r, c)
        self.steps_left -= 1
        if self.pos == tuple(self.goal):
            self.done, self.success = True, True
            return None
        if self.steps_left == 0:
            self.done = True
            return None
        return observation(self.pos, self.goal, self.steps_left, bumped)

    @property
    def reward(self) -> float:
        return 1.0 if self.success else 0.0


def sample_instances(rng: np.random.Generator, n: int, size: int, min_distance: int = 2) -> list[tuple]:
    """n (start, goal) pairs, uniform over all ordered pairs of cells at Manhattan distance >= min_distance."""
    cells = [(r, c) for r in range(size) for c in range(size)]
    pairs = [(a, b) for a in cells for b in cells if manhattan(a, b) >= min_distance]
    idx = rng.integers(0, len(pairs), size=n)
    return [pairs[i] for i in idx]


def optimal_reply(pos, goal) -> str:
    """A move that shortens the distance: the scripted expert of the tests."""
    if goal[0] < pos[0]:
        return "up"
    if goal[0] > pos[0]:
        return "down"
    return "left" if goal[1] < pos[1] else "right"
