"""Experiment grids of the lesson and a runner that keeps all GPUs and cores of one node busy.

Each stage is a list of runs. One run is one call of src/scripts/train_offline_online.py.
The runner starts PER_GPU runs on each GPU at the same time and starts the next run when one ends.

    python experiments.py list STAGE            # print the runs of a stage
    python experiments.py run STAGE --out DIR   # run them (the Slurm script calls this)

Stages: smoke, pilot, wave1, wave2, wave3 (see the functions below). wave2 and wave3 read the results of the earlier waves.
"""
import argparse
import glob
import itertools
import json
import os
import signal
import subprocess
import sys
import time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.path.join(HERE, "src", "scripts", "train_offline_online.py")
sys.path.insert(0, os.path.join(HERE, "src"))
from infrastructure import run_lock  # noqa: E402  (both modules: standard library only)
from infrastructure.csv_rows import float_rows  # noqa: E402

ENVS = {
    "cube-single": "cube-single-play-singletask-task1-v0",
    "cube-double": "cube-double-play-singletask-task1-v0",
    "antsoccer": "antsoccer-arena-navigate-singletask-task1-v0",
}
# Hyperparameter ranges of the handout (Sections 3 and 4).
SACBC_ALPHAS = [30, 100, 300, 1000]
FQL_ALPHAS = {"cube-single": [10, 30, 100, 300, 1000], "cube-double": [10, 100, 300, 1000], "antsoccer": [3, 10, 30, 100]}
IFQL_EXPECTILES = [0.85, 0.9, 0.95]
DSRL_NOISE_SCALES = [0.8, 1.0, 1.2]
QSM_INV_TEMPS = [10, 30, 100]
QSM_ALPHAS = [10, 30, 100]
OFFLINE_DATA = [10_000, 100_000, 1_000_000]
WSRL_STEPS = [1_000, 5_000, 20_000]
SELECTION_SEEDS = [0, 1]
FRESH_SEEDS = [2, 3, 4, 5, 6, 7, 8, 9]

FULL = dict(offline_training_steps=500_000, online_training_steps=100_000, log_interval=10_000, online_log_interval=1_000,
            eval_interval=50_000, online_eval_interval=10_000, num_eval_trajectories=25,
            final_eval_trajectories=100)
SMOKE = dict(offline_training_steps=2_000, online_training_steps=1_000, log_interval=500,
             eval_interval=1_000, online_eval_interval=500, num_eval_trajectories=2,
             final_eval_trajectories=2)


def run(group, env, base_config, seed, name, **kw):
    """One run: a dict of command-line flags of train_offline_online.py."""
    spec = dict(run_group=group, env_name=ENVS[env], base_config=base_config, seed=seed, exp_name=f"{env}_{name}")
    spec.update(kw)
    return spec


def own_method(env, seed, group, name, **kw):
    """The method of Part III with its defaults (configs/qcfql_config.py); kw overrides them."""
    alpha = {"cube-single": 300, "cube-double": 300, "antsoccer": 10}[env]
    base = dict(alpha=alpha, offline_ratio=0.5)
    base.update(kw)
    return run(group, env, "qcfql", seed, name, **base)


def stage_wave1():
    runs = []
    for a, s in itertools.product(SACBC_ALPHAS, SELECTION_SEEDS):
        runs.append(run("s1_sacbc", "cube-single", "sacbc", s, f"a{a}", alpha=a))
    for env, alphas in FQL_ALPHAS.items():
        for a, s in itertools.product(alphas, SELECTION_SEEDS):
            group = "s1_fql" if env == "cube-single" else "s2_fql"
            runs.append(run(group, env, "fql", s, f"a{a}", alpha=a))
    for env in ENVS:
        for e, s in itertools.product(IFQL_EXPECTILES, SELECTION_SEEDS):
            runs.append(run("s2_ifql", env, "ifql", s, f"e{e}", expectile=e))
        for n, s in itertools.product(DSRL_NOISE_SCALES, SELECTION_SEEDS):
            runs.append(run("s2_dsrl", env, "dsrl", s, f"n{n}", noise_scale=n))
        for i, a, s in itertools.product(QSM_INV_TEMPS, QSM_ALPHAS, SELECTION_SEEDS):
            runs.append(run("s2_qsm", env, "qsm", s, f"i{i}_a{a}", inv_temp=i, alpha=a))
        for s in SELECTION_SEEDS:
            runs.append(own_method(env, s, "s3_yours", "full"))
            runs.append(own_method(env, s, "s3_yours", "utd2", utd=2))
            runs.append(own_method(env, s, "s3_yours", "h1", chunk_length=1))
            runs.append(own_method(env, s, "s3_yours", "h10", chunk_length=10))
            runs.append(own_method(env, s, "s3_yours", "n32", num_samples=32))
            runs.append(own_method(env, s, "s3_yours", "c10", num_critics=10))
    # Part III compares the better of FQL and SAC+BC: SAC+BC on the two harder tasks too.
    for env in COMPARE_ENVS:
        for a, s in itertools.product(SACBC_ALPHAS, SELECTION_SEEDS):
            runs.append(run("s2_sacbc", env, "sacbc", s, f"a{a}", alpha=a))
    return runs


# ----------------------------------------------------------------------------------------------------------------------
# Reading results
# ----------------------------------------------------------------------------------------------------------------------

def run_dirs(root, group, prefix, need="done.json"):
    """Run folders of one configuration (one per seed) that hold the file `need` (default: finished runs)."""
    pattern = os.path.join(root, group, f"{prefix}_sd*")
    return sorted(d for d in glob.glob(pattern) if os.path.exists(os.path.join(d, need)))


def eval_rows(run_dir):
    """The complete rows of eval.csv (csv_rows.py: a run in training can show a line that is not complete)."""
    return float_rows(os.path.join(run_dir, "eval.csv"))


def success_at(run_dir, step):
    for r in eval_rows(run_dir):
        if int(r["step"]) == step:
            return r["eval/success_rate"]
    return None


def best_config(root, group, env, names, step, need="done.json"):
    """The configuration name with the highest mean success at `step` over its seeds."""
    scores = {}
    for name in names:
        dirs = run_dirs(root, group, f"{env}_{name}", need)
        vals = [success_at(d, step) for d in dirs]
        vals = [v for v in vals if v is not None]
        if vals:
            scores[name] = sum(vals) / len(vals)
    if not scores:
        raise RuntimeError(f"no finished runs for {group} {env}")
    return max(scores, key=scores.get), scores


def offline_phase_done(root, group, env, names):
    """True when every run of these configurations has saved its offline agent and started the online log."""
    for n in names:
        for s in SELECTION_SEEDS:
            ready = False
            for d in glob.glob(os.path.join(root, group, f"{env}_{n}_sd{s}_*")):
                tcsv = os.path.join(d, "train.csv")
                if not (os.path.exists(os.path.join(d, "agent_offline.pt")) and os.path.exists(tcsv)):
                    continue
                with open(tcsv) as f:  # the online loop rewrites the header once: wait for it
                    if "online/updates" in f.readline():
                        ready = True
                        break
            if not ready:
                return False
    return True


def stage_wave2(root, envs=None, offline_steps=500_000):
    """Online variants from the best FQL offline phase of each environment and seed (Sections 4.1 and 4.2).

    The best alpha is the one with the highest mean success at step 500k (end of the offline phase).
    """
    runs = []
    for env in envs or ENVS:
        group = "s1_fql" if env == "cube-single" else "s2_fql"
        names = [f"a{a}" for a in FQL_ALPHAS[env]]
        best, _ = best_config(root, group, env, names, step=offline_steps, need="agent_offline.pt")
        alpha = float(best[1:])
        for d in run_dirs(root, group, f"{env}_{best}", need="agent_offline.pt"):
            seed = int(d.split("_sd")[1].split("_")[0])
            for k in OFFLINE_DATA:
                runs.append(run("s2_offline", env, "fql", seed, f"{best}_k{k}", alpha=alpha, offline_data=k,
                                from_offline=d))
            for w in WSRL_STEPS:
                runs.append(run("s2_wsrl", env, "fql", seed, f"{best}_w{w}", alpha=alpha, wsrl_steps=w,
                                from_offline=d))
    return runs


def final_success(run_dir):
    """Success rate of the last evaluation (100 episodes after the online phase)."""
    rows = eval_rows(run_dir)
    return rows[-1]["eval/success_rate"] if rows else None


def best_final(root, group, env, names):
    """The configuration name with the highest mean final success over its finished seeds."""
    scores = {}
    for name in names:
        vals = [final_success(d) for d in run_dirs(root, group, f"{env}_{name}")]
        vals = [v for v in vals if v is not None]
        if vals:
            scores[name] = sum(vals) / len(vals)
    if not scores:
        raise RuntimeError(f"no finished runs for {group} {env}")
    return max(scores, key=scores.get), scores


def parse_name(name):
    """'a300_k100000' -> {'alpha': 300.0, 'offline_data': 100000}: the flags behind a configuration name."""
    keys = {"a": "alpha", "k": "offline_data", "w": "wsrl_steps", "e": "expectile", "n": "noise_scale", "i": "inv_temp"}
    out = {}
    for part in name.split("_"):
        out[keys[part[0]]] = float(part[1:]) if "." in part or part[0] in "aen" else int(part[1:])
    return out


COMPARE_ENVS = ["cube-double", "antsoccer"]
# Variants of the own method in wave1 that wave3 may pick ("h1" is the ablation without chunks, not a candidate).
OWN_VARIANTS = {"full": {}, "utd2": {"utd": 2}, "h10": {"chunk_length": 10}, "n32": {"num_samples": 32},
                "c10": {"num_critics": 10}}


def stage_wave3(root):
    """Part III: the best configuration of each method on fresh seeds, and the ablation of the own method.

    The configurations come from the selection seeds of wave1 and wave2 (final success after the online phase).
    Every run here is a full run: 500k offline steps, then 100k online steps.
    """
    runs = []
    for env in COMPARE_ENVS:
        fql_best, _ = best_config(root, "s2_fql", env, [f"a{a}" for a in FQL_ALPHAS[env]], step=500_000)
        fql_final, fql_scores = best_final(root, "s2_fql", env, [f"a{a}" for a in FQL_ALPHAS[env]])
        sacbc_best, sacbc_scores = best_final(root, "s2_sacbc", env, [f"a{a}" for a in SACBC_ALPHAS])
        # "Best of FQL or SAC+BC" of the handout: the base method with the higher final success.
        base_best = "sacbc" if sacbc_scores[sacbc_best] > fql_scores[fql_final] else "fql"
        k_best, _ = best_final(root, "s2_offline", env, [f"{fql_best}_k{k}" for k in OFFLINE_DATA])
        w_best, _ = best_final(root, "s2_wsrl", env, [f"{fql_best}_w{w}" for w in WSRL_STEPS])
        ifql_best, _ = best_final(root, "s2_ifql", env, [f"e{e}" for e in IFQL_EXPECTILES])
        dsrl_best, _ = best_final(root, "s2_dsrl", env, [f"n{n}" for n in DSRL_NOISE_SCALES])
        qsm_best, _ = best_final(root, "s2_qsm", env, [f"i{i}_a{a}" for i in QSM_INV_TEMPS for a in QSM_ALPHAS])
        own_best, _ = best_final(root, "s3_yours", env, list(OWN_VARIANTS))
        own_kw = dict(OWN_VARIANTS[own_best])
        for s in FRESH_SEEDS:
            if base_best == "sacbc":
                runs.append(run("s3_compare", env, "sacbc", s, f"sacbc_{sacbc_best}", **parse_name(sacbc_best)))
            else:
                runs.append(run("s3_compare", env, "fql", s, f"fql_{fql_final}", **parse_name(fql_final)))
            runs.append(run("s3_compare", env, "fql", s, f"offline_{k_best}", **parse_name(k_best)))
            runs.append(run("s3_compare", env, "fql", s, f"wsrl_{w_best}", **parse_name(w_best)))
            runs.append(run("s3_compare", env, "ifql", s, f"ifql_{ifql_best}", **parse_name(ifql_best)))
            runs.append(run("s3_compare", env, "dsrl", s, f"dsrl_{dsrl_best}", **parse_name(dsrl_best)))
            runs.append(run("s3_compare", env, "qsm", s, f"qsm_{qsm_best}", **parse_name(qsm_best)))
            runs.append(own_method(env, s, "s3_compare", f"yours_{own_best}", **own_kw))
            # Ablation: remove one part of the own method at a time.
            runs.append(own_method(env, s, "s3_ablation", f"yours_{own_best}_h1", **{**own_kw, "chunk_length": 1}))
            runs.append(own_method(env, s, "s3_ablation", f"yours_{own_best}_n1", **{**own_kw, "num_samples": 1}))
            runs.append(own_method(env, s, "s3_ablation", f"yours_{own_best}_r0", **{**own_kw, "offline_ratio": 0.0}))
    return runs


# ----------------------------------------------------------------------------------------------------------------------
# Runner
# ----------------------------------------------------------------------------------------------------------------------

def to_argv(spec, scale):
    flags = dict(scale)
    flags.update(spec)
    argv = []
    for k, v in flags.items():
        if v is None:
            continue
        argv += [f"--{k}", str(v)]
    return argv + ["--no_tqdm"]


def key_of(spec):
    """'s1_fql:cube-single': run group and environment of a run."""
    return f"{spec['run_group']}:{spec['exp_name'].split('_')[0]}"


def claims(out):
    """Keys that another runner works on now: $out/claims/<key>.json with an end time in the future."""
    live = {}
    for path in glob.glob(os.path.join(out, "claims", "*.json")):
        with open(path) as f:
            c = json.load(f)
        if c["until"] > time.time():
            live[c["key"]] = c
    return live


def write_claims(out, keys, hours):
    os.makedirs(os.path.join(out, "claims"), exist_ok=True)
    for k in keys:
        with open(os.path.join(out, "claims", k.replace(":", "__") + ".json"), "w") as f:
            json.dump({"key": k, "until": time.time() + 3600 * hours, "job": os.environ.get("SLURM_JOB_ID", "local"),
                       "pid": os.getpid()}, f)


def remove_claims(out, keys):
    for k in keys:
        path = os.path.join(out, "claims", k.replace(":", "__") + ".json")
        if os.path.exists(path):
            os.remove(path)


def has_done(out, spec):
    """True when a run folder for `spec` already has done.json."""
    pattern = os.path.join(out, spec["run_group"], f"{spec['exp_name']}_sd{spec['seed']}_*")
    return any(os.path.exists(os.path.join(d, "done.json")) for d in glob.glob(pattern))


def run_locked(out, spec):
    """True when a training process writes a run folder of `spec` now (fresh run.lock, see run_lock.py)."""
    pattern = os.path.join(out, spec["run_group"], f"{spec['exp_name']}_sd{spec['seed']}_*")
    return any(run_lock.is_live(d) for d in glob.glob(pattern))


def is_done(out, spec, mine=()):
    """Skip a run that has done.json (a later job resumes the stage) or whose group another runner claims."""
    if key_of(spec) in claims(out) and key_of(spec) not in mine:
        return True
    return has_done(out, spec)


DEFERRED_TRIES = 3  # a deferred function that fails this many times in a row on an idle runner is given up


def stop_children(active, grace_s=30.0):
    """Stop the training processes of this runner (the runner ends by an error or a signal)."""
    procs = [entry[0] for entry in active.values()]
    alive = [p for p in procs if p.poll() is None]
    for p in alive:
        p.terminate()
    t_end = time.time() + grace_s
    for p in alive:
        try:
            p.wait(timeout=max(0.1, t_end - time.time()))
        except subprocess.TimeoutExpired:
            p.kill()
    for entry in active.values():
        entry[4].close()  # the log file of the run
    if alive:
        print(f"[runner] stopped {len(alive)} training processes", flush=True)


def execute(runs, out, gpus, per_gpu, scale, python, deferred=(), only=None, mine=(), poll_s=2.0, wait_s=60.0):
    """Run all specs, PER_GPU at a time on each GPU. `deferred`: functions that return more specs once their
    inputs exist (they are asked again every minute until they return a list).

    One run has one writer. A run that another process works on waits in `external_pending`: its key is claimed
    by another runner, or its folder holds a fresh run.lock. The runner starts such a run only if that process
    ends without done.json. When the runner ends by an error or a signal, it stops its training processes first.
    """
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    os.makedirs(os.path.join(out, "manifests"), exist_ok=True)
    manifest = os.path.join(out, "manifests", f"{os.environ.get('SLURM_JOB_ID', 'local')}.txt")
    runs = list(runs)
    waiting = list(deferred)
    errors = defaultdict(int)  # deferred function name -> failures in a row
    gave_up = 0
    last_check = 0.0
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.join(HERE, "src")
    other_claims = {k for k in claims(out) if k not in mine}

    def external(spec):
        return key_of(spec) in other_claims or run_locked(out, spec)

    queue, external_pending = [], []
    for i, spec in enumerate(runs):
        if (only is not None and key_of(spec) not in only) or has_done(out, spec):
            continue
        if external(spec):
            external_pending.append((i, spec))
        else:
            queue.append((i, spec))
    print(f"[runner] {len(runs)} runs in the stage, {len(queue)} to run here, {len(external_pending)} in work elsewhere "
          "(the others: done or not in --only)", flush=True)
    active = {}  # pid -> (proc, gpu, index, start, log)
    load = defaultdict(int)
    status = []
    t_start = time.time()
    try:
        while queue or active or waiting or external_pending:
            idle = not queue and not active
            if (waiting or external_pending) and (idle or time.time() - last_check > wait_s):
                last_check = time.time()
                other_claims = {k for k in claims(out) if k not in mine}
                failed_now = []
                for fn in list(waiting):
                    try:
                        new = fn()
                    except Exception as err:  # e.g. an input file in writing: keep the training processes, ask again
                        errors[fn.__name__] += 1
                        failed_now.append(fn)
                        print(f"[runner] {time.time() - t_start:8.0f} s {fn.__name__} failed "
                              f"({errors[fn.__name__]} in a row): {type(err).__name__}: {err}", flush=True)
                        continue
                    errors[fn.__name__] = 0
                    if new is not None:
                        waiting.remove(fn)
                        added = 0
                        for spec in new:
                            if (only is not None and key_of(spec) not in only) or has_done(out, spec):
                                continue
                            idx = len(runs)
                            runs.append(spec)
                            if external(spec):
                                external_pending.append((idx, spec))
                            else:
                                queue.append((idx, spec))
                                added += 1
                        print(f"[runner] {time.time() - t_start:8.0f} s added {added} of {len(new)} runs: {fn.__name__}",
                              flush=True)
                if external_pending:
                    still_ext = []
                    for idx, spec in external_pending:
                        if has_done(out, spec):
                            continue
                        if external(spec):
                            still_ext.append((idx, spec))
                        else:
                            queue.append((idx, spec))
                    external_pending = still_ext
                if not queue and not active:
                    if external_pending:
                        time.sleep(wait_s)
                        continue
                    if waiting:
                        for fn in failed_now:
                            if errors[fn.__name__] >= DEFERRED_TRIES:
                                print(f"[runner] {time.time() - t_start:8.0f} s gave up {fn.__name__}", flush=True)
                                waiting.remove(fn)
                                gave_up += 1
                        retry = any(fn in waiting for fn in failed_now)
                        can_unblock = any(getattr(fn, "prereq_key", None) in other_claims for fn in waiting)
                        if retry or can_unblock:
                            time.sleep(wait_s)
                            continue
                        if waiting:
                            names = ", ".join(fn.__name__ for fn in waiting)
                            print(f"[runner] {time.time() - t_start:8.0f} s stopping wait for {names}: "
                                  "no active or claimed prerequisites remain", flush=True)
                            waiting.clear()
                        break
            while queue:
                gpu = min(gpus, key=lambda g: load[g])
                if load[gpu] >= per_gpu:
                    break
                i, spec = queue.pop(0)
                if has_done(out, spec):  # another process finished it since this runner listed it
                    continue
                if run_locked(out, spec):  # another process started it since then
                    external_pending.append((i, spec))
                    continue
                log = open(os.path.join(out, "logs", f"{i:04d}_{spec['run_group']}_{spec['exp_name']}_sd{spec['seed']}.log"), "w")
                e = dict(env, CUDA_VISIBLE_DEVICES=str(gpu))
                p = subprocess.Popen([python, TRAIN] + to_argv(spec, scale) + ["--save_root", out],
                                     cwd=out, env=e, stdout=log, stderr=subprocess.STDOUT)
                active[p.pid] = (p, gpu, i, time.time(), log)
                load[gpu] += 1
                with open(manifest, "a") as f:  # monitor_summary.py finds the runs of this job here
                    f.write(f"{spec['base_config']}\t{spec['run_group']}/{spec['exp_name']}_sd{spec['seed']}_*\n")
            if active:
                time.sleep(poll_s)
            for pid in list(active):
                p, gpu, i, t0, log = active[pid]
                if p.poll() is not None:
                    log.close()
                    load[gpu] -= 1
                    del active[pid]
                    status.append({"index": i, "code": p.returncode, "seconds": round(time.time() - t0, 1), **runs[i]})
                    note = ""
                    if p.returncode == run_lock.EXIT_LOCKED:  # the process found the lock of another process
                        external_pending.append((i, runs[i]))
                        note = " (in work elsewhere)"
                    print(f"[runner] {time.time() - t_start:8.0f} s run {i} exit {p.returncode}{note} after "
                          f"{time.time() - t0:.0f} s: {runs[i]['run_group']} {runs[i]['exp_name']} sd{runs[i]['seed']}",
                          flush=True)
    finally:
        stop_children(active)
        with open(os.path.join(out, f"runner_status_{int(t_start)}.json"), "w") as f:
            json.dump(status, f, indent=1)
    return gave_up + sum(1 for s in status if s["code"] not in (0, run_lock.EXIT_LOCKED))


def wave1_deferred(root, offline_steps=500_000, only=None):
    """wave1 also starts the Section 4.1 and 4.2 runs of an environment once its FQL runs passed step 500k."""
    fns = []
    for env in ENVS:
        if only is not None and f"s2_offline:{env}" not in only and f"s2_wsrl:{env}" not in only:
            continue
        group = "s1_fql" if env == "cube-single" else "s2_fql"
        names = [f"a{a}" for a in FQL_ALPHAS[env]]

        def fn(env=env, group=group, names=names):
            if offline_phase_done(root, group, env, names):
                return stage_wave2(root, [env], offline_steps)
            return None
        fn.__name__ = f"wave2_{env}"
        setattr(fn, "prereq_key", f"{group}:{env}")
        fns.append(fn)
    return fns


STAGES = {"wave1": lambda root: stage_wave1(), "wave2": stage_wave2, "wave3": stage_wave3}
DEFERRED = {"wave1": wave1_deferred}


def stage_smoke():
    """Every agent on every environment, a few thousand steps: checks the code paths, not the results."""
    runs = []
    for env in ENVS:
        runs.append(run("smoke", env, "sacbc", 0, "sacbc", alpha=100))
        runs.append(run("smoke", env, "fql", 0, "fql", alpha=100))
        runs.append(run("smoke", env, "fql", 0, "fql_k1000_w200", alpha=100, offline_data=1000, wsrl_steps=200))
        runs.append(run("smoke", env, "ifql", 0, "ifql", expectile=0.9))
        runs.append(run("smoke", env, "dsrl", 0, "dsrl", noise_scale=1.0))
        runs.append(run("smoke", env, "qsm", 0, "qsm", inv_temp=10, alpha=10))
        runs.append(own_method(env, 0, "smoke", "yours"))
    return runs


PILOT = dict(offline_training_steps=20_000, online_training_steps=5_000, log_interval=2_000,
             eval_interval=10_000, online_eval_interval=5_000, num_eval_trajectories=5,
             final_eval_trajectories=5)


def stage_pilot(per_gpu, gpus):
    """A short full-node load test: the agents of the lesson in a fixed mix, PER_GPU processes on each GPU."""
    mix = []
    for env in ENVS:
        mix += [run("pilot", env, "fql", 0, "fql", alpha=100), run("pilot", env, "sacbc", 0, "sacbc", alpha=100),
                run("pilot", env, "ifql", 0, "ifql", expectile=0.9), run("pilot", env, "dsrl", 0, "dsrl", noise_scale=1.0),
                run("pilot", env, "qsm", 0, "qsm", inv_temp=10, alpha=10), own_method(env, 0, "pilot", "yours")]
    runs = []
    for i in range(per_gpu * len(gpus)):
        spec = dict(mix[i % len(mix)])
        spec["seed"] = i // len(mix)
        runs.append(spec)
    return runs


def cap_per_gpu(per_gpu, mib_per_run=int(os.environ.get("MIB_PER_RUN", 1500))):
    """At most 0.9 x GPU memory / MIB_PER_RUN runs on one GPU (measured peak of one run: about 1400 MiB)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True).stdout.split()
    except (OSError, subprocess.CalledProcessError):
        return per_gpu
    cap = int(min(int(x) for x in out) * 0.9 // mib_per_run)
    if cap < per_gpu:
        print(f"[runner] per_gpu {per_gpu} -> {cap}: {min(int(x) for x in out)} MiB per GPU", flush=True)
    return min(per_gpu, cap)


def node_local_files():
    """In a Slurm job: copy the data sets into node memory (/dev/shm) and keep the inductor cache there.
    Many processes then read local files, not one network file system. Returns the folder to remove at the end."""
    job, data = os.environ.get("SLURM_JOB_ID"), os.environ.get("OGBENCH_DATA_DIR")
    if not job or not data or data.startswith("/dev/shm") or not os.path.isdir("/dev/shm"):
        return None
    import shutil
    local = f"/dev/shm/o2o_{job}"
    os.makedirs(os.path.join(local, "ogbench_data"), exist_ok=True)
    for f in glob.glob(os.path.join(data, "*.npz")):
        shutil.copy(f, os.path.join(local, "ogbench_data"))
    os.environ["OGBENCH_DATA_DIR"] = os.path.join(local, "ogbench_data")
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(local, "inductor")
    print(f"[runner] data sets and inductor cache in {local}", flush=True)
    return local


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["list", "run"])
    ap.add_argument("stage")
    ap.add_argument("--out", default=os.environ.get("O2O_RUNS", "runs"))
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--per_gpu", type=int, default=16)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--smoke", action="store_true", help="few steps for each run")
    ap.add_argument("--only", default=None, help="run only these GROUP:ENV keys, e.g. s1_fql:cube-single,...")
    ap.add_argument("--claim_hours", type=float, default=0,
                    help="with --only: other runners skip these keys for this many hours (or until this one ends)")
    args = ap.parse_args()

    gpus = [int(g) for g in args.gpus.split(",") if g != ""]
    args.per_gpu = cap_per_gpu(args.per_gpu)
    if args.stage == "smoke":
        runs, scale = stage_smoke(), SMOKE
    elif args.stage == "pilot":
        runs, scale = stage_pilot(args.per_gpu, gpus), PILOT
    else:
        runs, scale = STAGES[args.stage](args.out), (SMOKE if args.smoke else FULL)
    if args.cmd == "list":
        for spec in runs:
            print(" ".join(to_argv(spec, scale)))
        print(f"{len(runs)} runs", file=sys.stderr)
        return
    only = set(args.only.split(",")) if args.only else None
    deferred = DEFERRED[args.stage](args.out, only=only) if args.stage in DEFERRED and not args.smoke else ()
    mine = only if (only and args.claim_hours > 0) else set()
    if mine:
        write_claims(args.out, mine, args.claim_hours)
    local = node_local_files()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # so that `finally` in execute stops the children
    try:
        failed = execute(runs, args.out, gpus, args.per_gpu, scale, args.python, deferred, only, mine)
    finally:
        remove_claims(args.out, mine)
        if local:
            import shutil
            shutil.rmtree(local, ignore_errors=True)
    print(f"[runner] {len(runs)} runs, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
