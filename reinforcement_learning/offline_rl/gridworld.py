"""Gridworld of the NeurIPS 2020 Offline RL Tutorial Colab (cell 3 "Environment Code").

Ported from offline_rl_tutorial.ipynb in this folder; the notebook builds on Justin Fu's value iteration playground.
Changes (ours): randomness goes through a numpy Generator (seeded runs), `reset` returns the state (the notebook
returned the index into the start list), `step_stateless` works on Python 3 dict views. Everything else is the
notebook code: tiles, transition noise `teps`, observation types, reward = 1 on the R tile.
"""

from __future__ import annotations

import sys

import numpy as np

EMPTY = 110
WALL = 111
START = 112
REWARD = 113
OUT_OF_BOUNDS = 114
LAVA = 118

STR_MAP = {"O": EMPTY, "#": WALL, "S": START, "R": REWARD, "L": LAVA}
RENDER_DICT = {v: k for k, v in STR_MAP.items()}
RENDER_DICT[EMPTY] = " "
RENDER_DICT[START] = " "

ACT_NOOP, ACT_UP, ACT_DOWN, ACT_LEFT, ACT_RIGHT = 0, 1, 2, 3, 4
ACT_DICT = {ACT_NOOP: [0, 0], ACT_UP: [0, -1], ACT_LEFT: [-1, 0], ACT_RIGHT: [+1, 0], ACT_DOWN: [0, +1]}
ACT_TO_STR = {ACT_NOOP: "NOOP", ACT_UP: "UP", ACT_LEFT: "LEFT", ACT_RIGHT: "RIGHT", ACT_DOWN: "DOWN"}

OBS_ONEHOT = "onehot"
OBS_RANDOM = "random"
OBS_SMOOTH = "smooth"

# The maze of the notebook experiments (cell 14). S = start, R = reward, # = wall.
TUTORIAL_MAZE = "SOOOOOO#\\" + "O##O###O\\" + "OO#OO##O\\" + "O#RO#OO#\\"


class GridSpec:
    """A w x h array of tile codes. Index of tile (x, y) = x + y * w."""

    def __init__(self, w: int, h: int):
        self._data = np.zeros((w, h), dtype=np.int32)
        self._w = w
        self._h = h

    def __setitem__(self, key, val):
        self._data[key] = val

    def __getitem__(self, key):
        if self.out_of_bounds(key):
            raise IndexError("Out of bounds: " + str(key))
        return self._data[tuple(key)]

    def out_of_bounds(self, wh) -> bool:
        w, h = wh
        return not (0 <= w < self._w and 0 <= h < self._h)

    def find(self, value):
        return np.array(np.where(self._data == value)).T

    @property
    def spec(self):
        return self._data

    @property
    def width(self) -> int:
        return self._w

    @property
    def height(self) -> int:
        return self._h

    def __len__(self) -> int:
        return self._w * self._h

    def idx_to_xy(self, idx):
        if hasattr(idx, "__len__"):
            idx = np.asarray(idx)
            return np.c_[idx % self._w, np.floor(idx / self._w).astype(np.int32)]
        return np.array([idx % self._w, int(np.floor(idx / self._w))])

    def xy_to_idx(self, key):
        key = np.asarray(key)
        if key.ndim == 1:
            return int(key[0] + key[1] * self._w)
        if key.ndim == 2:
            return key[:, 0] + key[:, 1] * self._w
        raise NotImplementedError()


def spec_from_string(s: str, valmap=STR_MAP) -> GridSpec:
    """Rows separated by a backslash, e.g. "SOO\\\\O#R\\\\" is a 2 x 3 grid (notebook cell 0)."""
    if s.endswith("\\"):
        s = s[:-1]
    rows = s.split("\\")
    if len({len(r) for r in rows}) != 1:
        raise ValueError("all rows must have the same length")
    w, h = len(rows[0]), len(rows)
    gs = GridSpec(w, h)
    for i in range(h):
        for j in range(w):
            gs[j, i] = valmap[rows[i][j]]
    return gs


class TransitionModel:
    """With probability 1 - eps the commanded action; with eps a uniform legal action. Illegal moves become NOOP."""

    def __init__(self, gridspec: GridSpec, eps: float = 0.2):
        self.gs = gridspec
        self.eps = eps

    def get_aprobs(self, s: int, a: int) -> np.ndarray:
        legal = self._legal_moves(s)
        p = np.zeros(len(ACT_DICT))
        p[legal] = self.eps / len(legal)
        if a in legal:
            p[a] += 1.0 - self.eps
        else:
            p[ACT_NOOP] += 1.0 - self.eps
        return p

    def _legal_moves(self, s: int):
        xy = np.array(self.gs.idx_to_xy(s))
        return [m for m in ACT_DICT
                if not self.gs.out_of_bounds(xy + ACT_DICT[m]) and self.gs[xy + ACT_DICT[m]] != WALL]


class GridEnv:
    """States and actions are integers. 5 actions: NOOP, UP, DOWN, LEFT, RIGHT. Reward 1 per step on R, -1 on L."""

    def __init__(self, gridspec: GridSpec, teps: float = 0.0, observation_type: str = OBS_ONEHOT, dim_obs: int = 8,
                 rng: np.random.Generator | None = None):
        self.rng = rng if rng is not None else np.random.default_rng()
        self.num_states = len(gridspec)
        self.num_actions = 5
        self.obs_type = observation_type
        self.gs = gridspec
        self.model = TransitionModel(gridspec, eps=teps)
        self._transition_matrix = None
        self._transition_matrix = self.transition_matrix()
        self._state = None
        if self.obs_type in (OBS_RANDOM, OBS_SMOOTH):
            self.dim_obs = dim_obs
            self.obs_matrix = self.rng.standard_normal((self.num_states, self.dim_obs))
            if self.obs_type == OBS_SMOOTH:
                # Average features over the random-walk neighbours, 10 times: nearby states look alike (cell 3).
                trans = np.sum(self._transition_matrix, axis=1) / self.num_actions
                for _ in range(10):
                    cur = self.obs_matrix.copy()
                    for state in range(self.num_states):
                        self.obs_matrix[state] = trans[state].dot(cur)
        elif self.obs_type == OBS_ONEHOT:
            self.dim_obs = self.gs.width + self.gs.height
        else:
            raise ValueError(f"Invalid obs type {self.obs_type}")

    def observation(self, s: int) -> np.ndarray:
        if self.obs_type == OBS_ONEHOT:
            vec = np.zeros(self.gs.width + self.gs.height)
            xy = self.gs.idx_to_xy(s)
            vec[xy[0]] = 1.0
            vec[xy[1] + self.gs.width] = 1.0
            return vec
        return self.obs_matrix[s]

    def reward(self, s: int, a: int, ns: int) -> float:
        tile = self.gs[self.gs.idx_to_xy(s)]
        if tile == REWARD:
            return 1.0
        if tile == LAVA:
            return -1.0
        return 0.0

    def transitions(self, s: int, a: int) -> dict:
        if self.gs[self.gs.idx_to_xy(s)] == WALL:
            return {s: 1.0}
        aprobs = self.model.get_aprobs(s, a)
        out = {}
        for move in range(5):
            if aprobs[move] > 0:
                ns = self.gs.xy_to_idx(self.gs.idx_to_xy(s) + ACT_DICT[move])
                out[ns] = out.get(ns, 0.0) + aprobs[move]
        return out

    def initial_state_distribution(self) -> dict:
        starts = np.array(np.where(self.gs.spec == START)).T
        return {self.gs.xy_to_idx(starts[i]): 1.0 / len(starts) for i in range(len(starts))}

    def step_stateless(self, s: int, a: int):
        items = list(self.transitions(s, a).items())
        k = self.rng.choice(len(items), p=[p for _, p in items])
        ns = items[k][0]
        return ns, self.reward(s, a, ns)

    def reset(self) -> int:
        items = list(self.initial_state_distribution().items())
        self._state = items[self.rng.choice(len(items), p=[p for _, p in items])][0]
        return self._state

    def step(self, a: int):
        ns, r = self.step_stateless(self._state, a)
        self._state = ns
        return ns, r, False, {}

    def render(self, ostream=sys.stdout) -> None:
        ostream.write("-" * (self.gs.width + 2) + "\n")
        for h in range(self.gs.height):
            ostream.write("|")
            for w in range(self.gs.width):
                ostream.write("*" if self.gs.xy_to_idx((w, h)) == self._state else RENDER_DICT[self.gs[w, h]])
            ostream.write("|\n")
        ostream.write("-" * (self.gs.width + 2) + "\n")

    def transition_matrix(self) -> np.ndarray:
        """S x A x S array of P(s' | s, a)."""
        if self._transition_matrix is None:
            t = np.zeros((self.num_states, self.num_actions, self.num_states))
            for s in range(self.num_states):
                for a in range(self.num_actions):
                    for ns, prob in self.transitions(s, a).items():
                        t[s, a, ns] = prob
            self._transition_matrix = t
        return self._transition_matrix


def tutorial_env(observation_type: str = OBS_SMOOTH, seed: int = 0, teps: float = 0.0) -> GridEnv:
    """The 4 x 8 maze of the notebook experiments with smooth 8-D observations (cells 12 and 14)."""
    return GridEnv(spec_from_string(TUTORIAL_MAZE), teps=teps, observation_type=observation_type, dim_obs=8,
                   rng=np.random.default_rng(seed))
