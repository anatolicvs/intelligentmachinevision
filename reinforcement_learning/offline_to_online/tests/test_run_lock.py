"""Tests of the run lock: one training process for one run folder."""
import os
import sys
import tempfile
import time
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from infrastructure import run_lock as rl  # noqa: E402


class TestRunLock(unittest.TestCase):
    def test_acquire_writes_the_owner_and_release_removes_the_file(self):
        d = tempfile.mkdtemp()
        lock = rl.RunLock(d)
        lock.acquire()
        owner = rl.owner(d)
        self.assertEqual(owner["pid"], os.getpid())
        self.assertIn("host", owner)
        self.assertTrue(rl.is_live(d))
        lock.release()
        self.assertFalse(os.path.exists(os.path.join(d, rl.LOCK_NAME)))
        self.assertFalse(rl.is_live(d))

    def test_second_process_is_refused_while_the_lock_is_fresh(self):
        d = tempfile.mkdtemp()
        first = rl.RunLock(d)
        first.acquire()
        with self.assertRaises(rl.RunLocked):
            rl.RunLock(d).acquire()
        first.release()
        second = rl.RunLock(d)   # free again after the release
        second.acquire()
        second.release()

    def test_stale_lock_is_taken_over(self):
        d = tempfile.mkdtemp()
        path = os.path.join(d, rl.LOCK_NAME)
        with open(path, "w") as f:
            f.write('{"pid": 1, "host": "gone"}')
        old = time.time() - 2 * rl.STALE_S
        os.utime(path, (old, old))
        self.assertFalse(rl.is_live(d))
        lock = rl.RunLock(d)
        lock.acquire()
        self.assertEqual(rl.owner(d)["pid"], os.getpid())
        lock.release()

    def test_heartbeat_keeps_the_lock_fresh(self):
        d = tempfile.mkdtemp()
        lock = rl.RunLock(d, beat_s=0.05)
        lock.acquire()
        path = os.path.join(d, rl.LOCK_NAME)
        old = time.time() - 2 * rl.STALE_S
        os.utime(path, (old, old))           # as if the owner had been silent for a long time
        deadline = time.time() + 5.0
        while not rl.is_live(d) and time.time() < deadline:
            time.sleep(0.02)
        self.assertTrue(rl.is_live(d))       # the heartbeat thread refreshed the file time
        lock.release()

    def test_no_lock_file_means_not_live(self):
        self.assertFalse(rl.is_live(tempfile.mkdtemp()))
        self.assertIsNone(rl.owner(tempfile.mkdtemp()))


if __name__ == "__main__":
    unittest.main()
