# SPDX-License-Identifier: Apache-2.0
"""The server with a small stand-in for the policy, so no GPU is needed. install.sh runs this file inside the image."""
import concurrent.futures
import os
import sys
import threading
import time
import types
import unittest

import numpy as np

sizes, open_gate = [], threading.Event()


class Double:
    """Answers with 2 x the last position of each robot, and writes down how many robots came at once."""
    def __init__(self, folder, passes, engine):
        assert (folder, passes, engine) == ("/models/test", 10, "pytorch")

    def __call__(self, frames, positions):
        if frames.any():                # not a warm-up pass
            open_gate.wait(5)
            sizes.append(len(frames))
        return np.repeat(2 * positions[:, -1:], 8, axis=1)


sys.modules["policy"] = types.SimpleNamespace(PushT=Double)
os.environ.update(MODEL_DIR="/models/test", MODEL_VERSION="v7", MAX_BATCH="4", PASSES="10")
import player  # noqa: E402,F401  (it only has to load)
import server  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


def body(x: float) -> bytes:
    return np.ones(server.FRAMES, np.uint8).tobytes() + np.full(server.POSITIONS, x, np.float32).tobytes()


class Server(unittest.TestCase):
    def setUp(self):
        sizes.clear()
        open_gate.set()
        server.state["ready"] = False
        server.queue = server.asyncio.Queue()

    def ready(self, client) -> None:
        for _ in range(100):
            if client.get("/ready").status_code == 200:
                return
            time.sleep(.02)
        self.fail("never ready")

    def test_not_ready_before_the_model_is_loaded(self):
        self.assertEqual(TestClient(server.app).get("/ready").status_code, 503)

    def test_each_robot_gets_its_own_answer(self):
        with TestClient(server.app) as client, concurrent.futures.ThreadPoolExecutor(8) as pool:
            self.ready(client)
            answers = list(pool.map(lambda x: client.post("/act", content=body(x)).json(), range(8)))
        for x, answer in enumerate(answers):
            self.assertEqual(answer["targets"], [[2 * x, 2 * x]] * 8)
            self.assertEqual(answer["version"], "v7")

    def test_waiting_robots_share_one_pass_up_to_the_limit(self):
        with TestClient(server.app) as client, concurrent.futures.ThreadPoolExecutor(9) as pool:
            self.ready(client)
            open_gate.clear()           # the GPU is busy with the first robot while eight more arrive
            first = pool.submit(client.post, "/act", content=body(0))
            time.sleep(.3)
            others = [pool.submit(client.post, "/act", content=body(x)) for x in range(8)]
            time.sleep(.5)
            open_gate.set()
            for f in (first, *others):
                self.assertEqual(f.result().status_code, 200)
        self.assertEqual(sizes, [1, 4, 4])

    def test_robots_that_ask_at_nearly_the_same_moment_share_the_first_pass(self):
        with TestClient(server.app) as client, concurrent.futures.ThreadPoolExecutor(4) as pool:
            self.ready(client)
            server.GATHER_S = .3        # long enough for a slow test machine
            try:
                list(pool.map(lambda x: client.post("/act", content=body(x)), range(4)))
            finally:
                server.GATHER_S = 0
        self.assertEqual(sizes, [4])

    def test_wrong_size_is_refused_and_counted_answers_are_right(self):
        with TestClient(server.app) as client:
            self.ready(client)
            before = server.ANSWERS.labels("v7")._value.get()
            self.assertEqual(client.post("/act", content=b"too short").status_code, 400)
            self.assertEqual(client.post("/act", content=body(1)).status_code, 200)
            self.assertIn(f'policy_answers_total{{version="v7"}} {before + 1}', client.get("/metrics").text)


if __name__ == "__main__":
    unittest.main()
