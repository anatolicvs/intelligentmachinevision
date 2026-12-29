# SPDX-License-Identifier: Apache-2.0
"""Many games of PushT at once, spread over some processes. The policy answers for all of them together."""
import multiprocessing

import numpy as np

from policy import scaled

MEMORY = 4          # observations that a game keeps, the most that a recipe may ask for


def table(pipe, starts: list[int]) -> None:
    """One process: plays its games until all are over."""
    import gymnasium
    import gym_pusht  # noqa: F401  (registers the game)
    look = lambda o: scaled(np.concatenate([o["environment_state"], o["agent_pos"]]))  # noqa: E731
    envs = [gymnasium.make("gym_pusht/PushT-v0", obs_type="environment_state_agent_pos", max_episode_steps=300,
                           disable_env_checker=True) for _ in starts]
    seen = [[look(e.reset(seed=s)[0])] * MEMORY for e, s in zip(envs, starts)]
    won, over, covered = [False] * len(envs), [False] * len(envs), [0.0] * len(envs)
    while not all(over):
        pipe.send(np.array(seen))
        for i, actions in enumerate(pipe.recv()):
            for action in actions:
                if over[i]:
                    break
                view, _, success, cut, info = envs[i].step(np.clip((action + 1) * 256, 0, 512))
                seen[i] = [*seen[i][1:], look(view)]
                won[i], covered[i], over[i] = bool(success), max(covered[i], float(info["coverage"])), success or cut
    pipe.send((won, covered))


class Games:
    """Start this before the first use of the GPU: the processes are copies of this one."""

    def __init__(self, first: int, count: int, processes: int):
        self.parts = [p.tolist() for p in np.array_split(np.arange(first, first + count), processes) if len(p)]
        self.pipes = []
        for part in self.parts:
            mine, theirs = multiprocessing.Pipe()
            multiprocessing.get_context("fork").Process(target=table, args=(theirs, part), daemon=True).start()
            self.pipes.append(mine)

    def play(self, act) -> dict:
        """act: observations (games x 4 x 18) to actions (games x steps x 2)."""
        results = {}
        while len(results) < len(self.pipes):
            asking = {}
            for i, pipe in enumerate(self.pipes):
                if i not in results:
                    message = pipe.recv()
                    if isinstance(message, tuple):
                        results[i] = message
                    else:
                        asking[i] = message
            if asking:
                answers = np.split(act(np.concatenate(list(asking.values()))), np.cumsum([len(a) for a in asking.values()])[:-1])
                for i, answer in zip(asking, answers):
                    self.pipes[i].send(answer)
        won = [w for i in sorted(results) for w in results[i][0]]
        covered = [c for i in sorted(results) for c in results[i][1]]
        return {"games": len(won), "won": sum(won), "covered": round(sum(covered) / len(covered), 3)}
