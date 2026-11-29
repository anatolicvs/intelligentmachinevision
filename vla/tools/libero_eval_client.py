"""LIBERO client: run one task suite against an openpi policy server and write one JSON line for each episode.

Plain words. LIBERO is a simulated table with a Franka arm. A task is one sentence ("put the bowl on the plate").
One episode is one try from a fixed start state. The simulator says "done" when the goal holds: that is a success.
This client sends two camera images, the gripper pose and the sentence to the policy server. The server sends 10
actions. The client executes 5 of them and asks again.

Protocol. The episode loop follows openpi `examples/libero/main.py` (commit 215abfb, Apache-2.0), lines 48-186:
the same start states, seed, wait steps, step limits, image rotation, image size and replan interval. Changes
against that file:
  1. It writes a JSON line for each episode (upstream only logs the totals).
  2. An error of the policy server stops the run. Upstream counts each later episode as a failure (main.py:160-162).
  3. A simulator error counts as a failure, as upstream does, and the line stores the error text.
  4. It can select task ids, and it closes the environment after each task.
  5. It writes a video for each failure (upstream writes one video per task and result, main.py:168-174).
`quat2axisangle` comes from robosuite (upstream holds a copy of that function, main.py:199-214).
Check against the unchanged main.py: slurms/vla_libero_upstream_check.sh (job 26017124: the same result in 39 of
40 trials; two runs of this client agree in 39 of 40, because a run is not deterministic).

Python 3.8, in the LIBERO environment (not in the pixi environment), with a running server:
  $OPENPI_ROOT/libero_venv/bin/python vla/tools/libero_eval_client.py --suite libero_spatial --port 8000 \
      --out episodes.jsonl
slurms/vla_libero_eval.sh starts the server, this client and the GPU memory log.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import socket
import sys
import time
from pathlib import Path

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
# Step limit for each suite: openpi examples/libero/main.py:60-69 (the longest training demo plus a margin).
MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520, "libero_90": 400}
LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]  # main.py:17, "do nothing" while the objects settle
LIBERO_ENV_RESOLUTION = 256  # main.py:18, the render size of the training data


def parse_task_ids(text: str, n_tasks: int) -> list:
    """'' -> all tasks; '0,3,7' or '0-4' or '0-1,5' -> those ids. Raises ValueError outside 0..n_tasks-1."""
    if not text.strip():
        return list(range(n_tasks))
    ids = []
    for part in text.split(","):
        if "-" in part:
            first, last = part.split("-")
            ids += list(range(int(first), int(last) + 1))
        else:
            ids.append(int(part))
    if len(set(ids)) != len(ids) or any(not 0 <= i < n_tasks for i in ids):
        raise ValueError(f"task ids must be unique and in 0..{n_tasks - 1}: {text!r}")
    return ids


def episode_record(suite, task_id, task, trial, success, steps, seconds, seed, **extra) -> dict:
    """One line of the episode file. The first 8 keys are the contract that vla/tools/libero_eval_report.py reads."""
    record = {"suite": suite, "task_id": int(task_id), "task": str(task), "trial": int(trial), "success": bool(success),
              "steps": int(steps), "seconds": round(float(seconds), 3), "seed": int(seed)}
    record.update(extra)
    return record


def run(args) -> int:
    import numpy as np
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from openpi_client import image_tools
    from openpi_client import websocket_client_policy
    from robosuite.utils.transform_utils import quat2axisangle

    np.random.seed(args.seed)  # main.py:50
    task_suite = benchmark.get_benchmark_dict()[args.suite]()
    task_ids = parse_task_ids(args.task_ids, task_suite.n_tasks)
    max_steps = MAX_STEPS[args.suite]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.videos != "none":
        import imageio
        Path(args.video_dir).mkdir(parents=True, exist_ok=True)
    client = websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
    job, host = os.environ.get("SLURM_JOB_ID", "local"), socket.gethostname()
    episodes = successes = 0
    print(f"[libero_eval_client] suite {args.suite}, tasks {task_ids}, {args.trials} trials per task, seed {args.seed}, "
          f"step limit {max_steps}", flush=True)

    with out.open("a") as handle:
        for task_id in task_ids:
            task = task_suite.get_task(task_id)
            initial_states = task_suite.get_task_init_states(task_id)  # fixed start states of this task
            if args.trials > len(initial_states):
                raise ValueError(f"task {task_id} has {len(initial_states)} start states, asked for {args.trials} trials")
            bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
            env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=LIBERO_ENV_RESOLUTION, camera_widths=LIBERO_ENV_RESOLUTION)
            env.seed(args.seed)  # main.py:195: the seed changes object positions even with a fixed start state
            task_successes = 0
            for trial in range(args.trials):
                start = time.time()
                env.reset()
                action_plan = collections.deque()
                obs = env.set_init_state(initial_states[trial])
                t, done, error, frames, infer_ms = 0, False, None, [], []
                while t < max_steps + args.num_steps_wait:
                    try:
                        if t < args.num_steps_wait:  # the simulator drops the objects: wait until they rest
                            obs, _, done, _ = env.step(LIBERO_DUMMY_ACTION)
                            t += 1
                            continue
                        # Rotate both images by 180 degrees: the training data has this rotation (main.py:114-116).
                        img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                        wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                        img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, args.resize_size, args.resize_size))
                        wrist = image_tools.convert_to_uint8(image_tools.resize_with_pad(wrist, args.resize_size, args.resize_size))
                        frames.append(img)
                        if not action_plan:
                            element = {
                                "observation/image": img,
                                "observation/wrist_image": wrist,
                                "observation/state": np.concatenate(
                                    (obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])),
                                "prompt": str(task.language),
                            }
                            try:
                                reply = client.infer(element)
                            except Exception as failure:  # no policy: stop, do not count failures (change 2)
                                print(f"[libero_eval_client] policy server error, run stopped: {failure!r}", file=sys.stderr, flush=True)
                                return 2
                            infer_ms.append(float(reply.get("server_timing", {}).get("infer_ms", float("nan"))))
                            chunk = reply["actions"]
                            assert len(chunk) >= args.replan_steps, f"the policy predicts only {len(chunk)} steps"
                            action_plan.extend(chunk[: args.replan_steps])
                        action = action_plan.popleft()
                        obs, _, done, _ = env.step(action.tolist())
                        if done:
                            break
                        t += 1
                    except Exception as failure:  # simulator error: a failure, as upstream (change 3)
                        error = repr(failure)
                        print(f"[libero_eval_client] simulator error: {error}", file=sys.stderr, flush=True)
                        break
                success = bool(done) and error is None
                # Policy actions that the simulator executed: the wait steps do not count. A timeout gives max_steps.
                steps = t - args.num_steps_wait + 1 if success else max(0, t - args.num_steps_wait)
                seconds = time.time() - start
                record = episode_record(
                    args.suite, task_id, task.language, trial, success, steps, seconds, args.seed, max_steps=max_steps,
                    infer_calls=len(infer_ms), infer_ms_mean=round(sum(infer_ms) / len(infer_ms), 2) if infer_ms else None,
                    infer_ms_max=round(max(infer_ms), 2) if infer_ms else None, error=error, job=job, host=host)
                handle.write(json.dumps(record) + "\n")
                handle.flush()
                episodes += 1
                successes += success
                task_successes += success
                if args.videos == "all" or (args.videos == "failures" and not success):
                    name = f"{args.suite}_task{task_id:02d}_trial{trial:02d}_{'success' if success else 'failure'}.mp4"
                    imageio.mimwrite(str(Path(args.video_dir) / name), [np.asarray(x) for x in frames], fps=10)
                print(f"[libero_eval_client] task {task_id} trial {trial}: {'success' if success else 'FAILURE'}, {steps} steps, "
                      f"{seconds:.1f} s | total {successes}/{episodes}", flush=True)
            env.close()
            print(f"[libero_eval_client] task {task_id} done: {task_successes}/{args.trials}  ({task.language})", flush=True)
    print(f"[libero_eval_client] suite {args.suite} done: {successes}/{episodes} episodes succeeded -> {out}", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """The defaults are the defaults of openpi examples/libero/main.py:26-45."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--suite", default="libero_spatial", choices=sorted(MAX_STEPS))
    ap.add_argument("--task-ids", default="", help="for example '0,1' or '0-4'; empty: all tasks of the suite")
    ap.add_argument("--trials", type=int, default=50, help="trials for each task (main.py:38); LIBERO has 50 start states for a task")
    ap.add_argument("--seed", type=int, default=7, help="environment seed (main.py:45)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--resize-size", type=int, default=224, help="image side that the policy gets (main.py:28)")
    ap.add_argument("--replan-steps", type=int, default=5, help="actions executed from each chunk (main.py:29)")
    ap.add_argument("--num-steps-wait", type=int, default=10, help="steps without action at the start (main.py:37)")
    ap.add_argument("--out", required=True, help="episode file (JSON lines); the client appends")
    ap.add_argument("--videos", default="none", choices=["none", "failures", "all"])
    ap.add_argument("--video-dir", default="libero_videos")
    return ap


def main() -> int:
    return run(build_parser().parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
