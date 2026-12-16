"""Tests of the stage runner: run counts, claims of two runners on one stage, the GPU memory cap."""
import os
import sys
import tempfile
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import experiments as e  # noqa: E402


class TestStages(unittest.TestCase):
    def test_wave1_size(self):
        runs = e.stage_wave1()
        self.assertEqual(len(runs), 176)
        self.assertEqual(len({(r["run_group"], r["exp_name"], r["seed"]) for r in runs}), 176)

    def test_key_of(self):
        spec = {"run_group": "s1_fql", "exp_name": "cube-single_a300", "seed": 0}
        self.assertEqual(e.key_of(spec), "s1_fql:cube-single")


class TestClaims(unittest.TestCase):
    def test_claimed_keys_are_skipped_by_others_only(self):
        out = tempfile.mkdtemp()
        runs = e.stage_wave1()
        mine = {"s1_fql:cube-single", "s1_sacbc:cube-single"}
        n_claimed = sum(e.key_of(r) in mine for r in runs)
        self.assertGreater(n_claimed, 0)
        e.write_claims(out, mine, hours=1)
        self.assertEqual(sum(e.is_done(out, r) for r in runs), n_claimed)   # another runner
        self.assertEqual(sum(e.is_done(out, r, mine) for r in runs), 0)     # the runner that claimed
        e.remove_claims(out, mine)
        self.assertEqual(sum(e.is_done(out, r) for r in runs), 0)

    def test_expired_claim_is_ignored(self):
        out = tempfile.mkdtemp()
        e.write_claims(out, {"s1_fql:cube-single"}, hours=-1)
        self.assertEqual(e.claims(out), {})


class TestMemoryCap(unittest.TestCase):
    def cap(self, mib_text, per_gpu):
        done = mock.Mock(stdout=mib_text)
        with mock.patch.object(e.subprocess, "run", return_value=done):
            return e.cap_per_gpu(per_gpu, mib_per_run=1500)

    def test_cap(self):
        self.assertEqual(self.cap("46068\n46068\n", 44), 27)       # 0.9 * 46068 / 1500 = 27.6
        self.assertEqual(self.cap("81920\n81920\n", 44), 44)       # cap 49 is above the request
        self.assertEqual(self.cap("143771\n", 60), 60)             # cap 86

    def test_no_nvidia_smi(self):
        with mock.patch.object(e.subprocess, "run", side_effect=OSError):
            self.assertEqual(e.cap_per_gpu(44), 44)


class TestDeferredAndExit(unittest.TestCase):
    def test_wave1_deferred_filters_by_only(self):
        out = tempfile.mkdtemp()
        self.assertEqual(len(e.wave1_deferred(out)), 3)
        only_single = {"s1_fql:cube-single", "s2_offline:cube-single", "s2_wsrl:cube-single"}
        self.assertEqual([fn.__name__ for fn in e.wave1_deferred(out, only=only_single)], ["wave2_cube-single"])
        only_sacbc = {"s2_sacbc:cube-double", "s2_sacbc:antsoccer"}
        self.assertEqual(e.wave1_deferred(out, only=only_sacbc), [])

    def test_offline_phase_done_handles_missing_csv(self):
        out = tempfile.mkdtemp()
        d = os.path.join(out, "s2_fql", "cube-double_a10_sd0_a10.0_online_offline")
        os.makedirs(d)
        open(os.path.join(d, "agent_offline.pt"), "w").close()
        self.assertFalse(e.offline_phase_done(out, "s2_fql", "cube-double", ["a10"]))

    def test_execute_does_not_deadlock_on_unsatisfied_deferred(self):
        out = tempfile.mkdtemp()
        def never_ready():
            return None
        never_ready.__name__ = "wave2_cube-double"
        setattr(never_ready, "prereq_key", "s2_fql:cube-double")
        failed = e.execute([], out, [0], 1, {}, sys.executable, deferred=[never_ready], poll_s=0.01, wait_s=0.01)
        self.assertEqual(failed, 0)

    def test_execute_waits_for_external_claim_then_runs_leftover(self):
        out = tempfile.mkdtemp()
        spec = e.run("s2_fql", "cube-double", "fql", 0, "a10", alpha=10)
        e.write_claims(out, {"s2_fql:cube-double"}, hours=1)
        calls = {"n": 0}
        real_claims = e.claims

        def shrinking_claims(root):
            calls["n"] += 1
            if calls["n"] >= 3:
                e.remove_claims(root, {"s2_fql:cube-double"})
            return real_claims(root)

        fake_proc = mock.Mock(pid=12345)
        fake_proc.poll.return_value = 0
        fake_proc.returncode = 0
        with mock.patch.object(e, "claims", side_effect=shrinking_claims), \
             mock.patch.object(e.subprocess, "Popen", return_value=fake_proc) as popen:
            failed = e.execute([spec], out, [0], 1, {}, sys.executable, poll_s=0.01, wait_s=0.01)
        self.assertEqual(failed, 0)
        self.assertEqual(popen.call_count, 1)


class TestEvalRows(unittest.TestCase):
    HEADER = "eval/success_rate,eval/num_trajectories,eval/mean_length,step\n"

    def write(self, text):
        d = tempfile.mkdtemp()
        with open(os.path.join(d, "eval.csv"), "w") as f:
            f.write(text)
        return d

    def test_complete_rows(self):
        d = self.write(self.HEADER + "0.5,25.0,100.0,50000\n1.0,100,34.11,600000\n")
        rows = e.eval_rows(d)
        self.assertEqual([r["step"] for r in rows], [50000.0, 600000.0])
        self.assertEqual(e.success_at(d, 50000), 0.5)
        self.assertEqual(e.final_success(d), 1.0)

    def test_rows_that_are_not_complete_are_skipped(self):
        d = self.write(self.HEADER
                       + "0.5,25.0,100.0,50000\n"
                       + "0.6,25.0\n"                       # too few fields: the writer was stopped in the line
                       + "0.7,25.0,90.0,150000,0.1,2\n"     # too many fields: two lines in one
                       + "0.8,\0\0\0,80.0,200000\n"         # NUL bytes: a hole in the file
                       + "0.9,25.0,abc,250000\n"            # not a number
                       + "1.0,25.0,70.0,3000")              # last line without its line end: still in writing
        rows = e.eval_rows(d)
        self.assertEqual([r["step"] for r in rows], [50000.0])
        self.assertIsNone(e.success_at(d, 300000))

    def test_header_only(self):
        d = self.write(self.HEADER)
        self.assertEqual(e.eval_rows(d), [])
        self.assertIsNone(e.final_success(d))


class TestOneWriterForOneRun(unittest.TestCase):
    """Two runners on one output folder must not start the same run two times."""

    def fake_proc(self, code=0):
        p = mock.Mock(pid=4242)
        p.poll.return_value = code
        p.returncode = code
        return p

    def run_dir(self, out, spec, lock_age_s=None):
        d = os.path.join(out, spec["run_group"], f"{spec['exp_name']}_sd{spec['seed']}_a10.0_online_offline")
        os.makedirs(d)
        if lock_age_s is not None:
            path = os.path.join(d, e.run_lock.LOCK_NAME)
            open(path, "w").close()
            t = time.time() - lock_age_s
            os.utime(path, (t, t))
        return d

    def test_run_with_a_live_lock_is_not_started(self):
        out = tempfile.mkdtemp()
        spec = e.run("s2_fql", "cube-double", "fql", 0, "a10", alpha=10)
        d = self.run_dir(out, spec, lock_age_s=0)
        self.assertTrue(e.run_locked(out, spec))
        checks = {"n": 0}
        real = e.run_locked

        def other_runner_finishes(root, s):
            checks["n"] += 1
            if checks["n"] == 3:      # the other process ends: it writes done.json and removes its lock
                open(os.path.join(d, "done.json"), "w").close()
                os.remove(os.path.join(d, e.run_lock.LOCK_NAME))
            return real(root, s)

        with mock.patch.object(e, "run_locked", side_effect=other_runner_finishes), \
             mock.patch.object(e.subprocess, "Popen", return_value=self.fake_proc()) as popen:
            failed = e.execute([spec], out, [0], 1, {}, sys.executable, poll_s=0.01, wait_s=0.01)
        self.assertEqual(failed, 0)
        self.assertEqual(popen.call_count, 0)

    def test_run_with_a_stale_lock_is_started(self):
        out = tempfile.mkdtemp()
        spec = e.run("s2_fql", "cube-double", "fql", 0, "a10", alpha=10)
        self.run_dir(out, spec, lock_age_s=2 * e.run_lock.STALE_S)
        self.assertFalse(e.run_locked(out, spec))
        with mock.patch.object(e.subprocess, "Popen", return_value=self.fake_proc()) as popen:
            failed = e.execute([spec], out, [0], 1, {}, sys.executable, poll_s=0.01, wait_s=0.01)
        self.assertEqual(failed, 0)
        self.assertEqual(popen.call_count, 1)

    def test_exit_code_of_a_refused_run_is_not_a_failure(self):
        out = tempfile.mkdtemp()
        spec = e.run("s2_fql", "cube-double", "fql", 0, "a10", alpha=10)
        d = os.path.join(out, spec["run_group"], f"{spec['exp_name']}_sd{spec['seed']}_a10.0_online_offline")

        def popen(*a, **k):           # the child finds the lock of another process and stops with EXIT_LOCKED
            os.makedirs(d, exist_ok=True)
            open(os.path.join(d, "done.json"), "w").close()   # that process ends before the next check
            return self.fake_proc(e.run_lock.EXIT_LOCKED)

        with mock.patch.object(e.subprocess, "Popen", side_effect=popen) as p:
            failed = e.execute([spec], out, [0], 1, {}, sys.executable, poll_s=0.01, wait_s=0.01)
        self.assertEqual(failed, 0)
        self.assertEqual(p.call_count, 1)


class TestRunnerKeepsItsChildren(unittest.TestCase):
    def test_error_in_a_deferred_function_does_not_stop_the_runner(self):
        out = tempfile.mkdtemp()
        calls = {"n": 0}

        def broken_then_ready():
            calls["n"] += 1
            if calls["n"] == 1:
                raise TypeError("float() argument must be a string or a real number, not 'NoneType'")
            return []
        broken_then_ready.__name__ = "wave2_antsoccer"
        setattr(broken_then_ready, "prereq_key", "s2_fql:antsoccer")
        failed = e.execute([], out, [0], 1, {}, sys.executable, deferred=[broken_then_ready], poll_s=0.01, wait_s=0.01)
        self.assertEqual(failed, 0)
        self.assertEqual(calls["n"], 2)

    def test_children_are_stopped_when_the_runner_fails(self):
        out = tempfile.mkdtemp()
        spec = e.run("s2_fql", "cube-double", "fql", 0, "a10", alpha=10)
        child = mock.Mock(pid=77)
        child.poll.side_effect = [None, RuntimeError("runner bug"), None, 0]
        with mock.patch.object(e.subprocess, "Popen", return_value=child):
            with self.assertRaises(RuntimeError):
                e.execute([spec], out, [0], 1, {}, sys.executable, poll_s=0.01, wait_s=0.01)
        child.terminate.assert_called_once()


if __name__ == "__main__":
    unittest.main()
