"""ExperimentGrid, call_experiment and the directory naming scheme.

A native re-implementation of `spinup/utils/run_utils.py` (Spinning Up).
The naming rules copy the original. Two parts are ours:
- One clock per grid. All seeds of a variant land in one folder, also on Slurm.
- A backend: "local" runs the experiments in series, "slurm" submits one
  array task per experiment. Both start `experiments.run_entrypoint`.
"""

import importlib
import importlib.util
import inspect
import itertools
import json
import os
import re
import shlex
import string
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

from .logx import convert_json, save_config
from .user_config import (
    DEFAULT_DATA_DIR,
    DEFAULT_SHORTHAND,
    FORCE_DATESTAMP,
    RL_DIR,
    WAIT_BEFORE_LAUNCH,
)

REPO_ROOT = RL_DIR.parent
SLURM_SCRIPT = REPO_ROOT / "slurms" / "rl_experiment_grid.sh"
LINE = "=" * 72
VALID_CHARS = "-_" + string.ascii_letters + string.digits


# ---------------------------------------------------------------- names


def valid_str(v):
    """Turn a value into text that is safe in a directory name.

    A function or class gives its __name__. A list gives its items joined by "-".
    Each other character that is not a letter, digit, "-" or "_" becomes "-".
    """
    if hasattr(v, "__name__"):
        return valid_str(v.__name__)
    if isinstance(v, (list, tuple)):
        return "-".join(valid_str(x) for x in v)
    return "".join(c if c in VALID_CHARS else "-" for c in str(v).lower())


def all_bools(vals):
    return all(isinstance(v, bool) for v in vals)


def default_shorthand(key):
    """First three letters of each colon-separated part, letters and digits only.

    "clip_ratio" -> "cli", "ac_kwargs:activation" -> "ac-act".
    """
    def shear(part):
        return "".join(c for c in part[:3] if c in string.ascii_letters + string.digits)
    return "-".join(shear(part) for part in key.split(":"))


def setup_logger_kwargs(exp_name, seed=None, data_dir=None, datestamp=False, now=None):
    """Return dict(output_dir, exp_name) for one run.

    data_dir/[YYYY-MM-DD_]exp_name/[YYYY-MM-DD_HH-MM-SS-]exp_name_s[seed]
    NOW (a time.struct_time) fixes the clock. The default is the current time.
    """
    datestamp = datestamp or FORCE_DATESTAMP
    now = time.localtime() if now is None else now
    relpath = (time.strftime("%Y-%m-%d_", now) if datestamp else "") + exp_name
    if seed is not None:
        prefix = time.strftime("%Y-%m-%d_%H-%M-%S-", now) if datestamp else ""
        relpath = os.path.join(relpath, f"{prefix}{exp_name}_s{seed}")
    data_dir = data_dir or DEFAULT_DATA_DIR
    return dict(output_dir=os.path.join(data_dir, relpath), exp_name=exp_name)


def unflatten(flat):
    """{"ac_kwargs:hidden_sizes": [64]} -> {"ac_kwargs": {"hidden_sizes": [64]}}."""
    nested = {}
    for key, value in flat.items():
        head, _, rest = key.partition(":")
        if not rest:
            if head in nested:
                raise ValueError(f"two values for the key {head!r}")
            nested[head] = value
            continue
        sub = nested.setdefault(head, {})
        if not isinstance(sub, dict):
            raise ValueError(f"two values for the key {head!r}")
        sub[rest] = value
    return {k: unflatten(v) if isinstance(v, dict) and any(":" in s for s in v) else v
            for k, v in nested.items()}


# ---------------------------------------------- references across processes


def callable_ref(obj):
    """Return "module:qualname" for a module-level function or class.

    A function in a script that runs as __main__ gives "/abs/path/script.py:name".
    A lambda or a nested function has no such name: another process cannot load it.
    """
    qualname = getattr(obj, "__qualname__", "")
    module = getattr(obj, "__module__", None)
    if not qualname or "<" in qualname or module is None:
        raise ValueError(f"{obj!r} is not a module-level function or class")
    if module == "__main__":
        path = getattr(sys.modules["__main__"], "__file__", None)
        if path is None:
            raise ValueError(f"{obj!r} lives in an interactive session")
        module = str(Path(path).resolve())
    return f"{module}:{qualname}"


def load_ref(ref):
    """Import the object that callable_ref() named."""
    module_name, _, qualname = ref.rpartition(":")
    if module_name.endswith(".py"):
        name = "grid_script_" + Path(module_name).stem
        spec = importlib.util.spec_from_file_location(name, module_name)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)  # __name__ is not "__main__": the grid does not run again
    else:
        module = importlib.import_module(module_name)
    obj = module
    for part in qualname.split("."):
        obj = getattr(obj, part)
    return obj


def encode_value(v):
    """JSON form of a hyperparameter value. A function or class becomes {"__ref__": ...}."""
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, dict):
        return {str(k): encode_value(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [encode_value(x) for x in v]
    if callable(v):
        return {"__ref__": callable_ref(v)}
    raise TypeError(f"cannot send {v!r} ({type(v).__name__}) to another process")


def decode_value(v):
    if isinstance(v, dict):
        if set(v) == {"__ref__"}:
            return load_ref(v["__ref__"])
        return {k: decode_value(x) for k, x in v.items()}
    if isinstance(v, list):
        return [decode_value(x) for x in v]
    return v


# ---------------------------------------------------------- one experiment


def resolve_num_cpu(num_cpu):
    """"auto" -> the CPUs that this process may use (Slurm limits this set)."""
    if num_cpu == "auto":
        try:
            return len(os.sched_getaffinity(0))
        except AttributeError:
            return os.cpu_count() or 1
    num_cpu = int(num_cpu)
    if num_cpu < 1:
        raise ValueError("num_cpu must be 1 or more, or 'auto'")
    return num_cpu


def _make_gym_env(env_name):
    import gymnasium
    return gymnasium.make(env_name)


def thunk_defaults(thunk):
    params = inspect.signature(thunk).parameters.values()
    return {p.name: p.default for p in params if p.default is not inspect.Parameter.empty}


def call_experiment(exp_name, thunk, seed=0, num_cpu=1, data_dir=None, datestamp=False, **kwargs):
    """Run THUNK(**kwargs) once, with a seed, a CPU budget and an output directory.

    - kwargs["seed"] = seed.
    - kwargs["logger_kwargs"] comes from setup_logger_kwargs(), unless you give it.
    - env_name="CartPole-v1" becomes env_fn=lambda: gymnasium.make("CartPole-v1").
    - num_cpu sets the torch threads. Spinning Up starts num_cpu MPI processes instead.
    - config.json gets every argument of THUNK, defaults included.
    """
    num_cpu = resolve_num_cpu(num_cpu)
    os.environ["OMP_NUM_THREADS"] = str(num_cpu)
    if "torch" in sys.modules:
        sys.modules["torch"].set_num_threads(num_cpu)

    kwargs["seed"] = seed
    if "logger_kwargs" not in kwargs:
        kwargs["logger_kwargs"] = setup_logger_kwargs(exp_name, seed, data_dir, datestamp)
    output_dir = kwargs["logger_kwargs"]["output_dir"]

    config = {**thunk_defaults(thunk), **kwargs, "exp_name": exp_name, "num_cpu": num_cpu}
    config["thunk"] = convert_json(thunk)
    if "env_name" in kwargs:
        config.pop("env_fn", None)
        kwargs["env_fn"] = partial(_make_gym_env, kwargs.pop("env_name"))

    print(f"{LINE}\nRunning experiment:\n\n{exp_name}\n\nwith kwargs:\n")
    print(json.dumps(convert_json(config), indent=4, sort_keys=True))
    print(LINE, flush=True)
    save_config(config, output_dir)

    thunk(**kwargs)

    print(f"\n{LINE}\nEnd of experiment.\n\nPlot results from this run with:\n\n"
          f"python -m experiments.plot {output_dir}\n{LINE}\n", flush=True)
    return output_dir


# ------------------------------------------------------------- the grid


class ExperimentGrid:
    """Run one thunk over every combination of hyperparameter values.

    eg = ExperimentGrid(name="ppo_so100")
    eg.add("seed", [0, 10, 20])
    eg.add("clip_ratio", [0.1, 0.2])            # shorthand "cli"
    eg.add("ac_kwargs:hidden_sizes", [[64], [64, 64]], "hid")
    eg.run(ppo, num_cpu=1)                      # 3 x 2 x 2 = 12 experiments
    """

    def __init__(self, name=""):
        if not isinstance(name, str):
            raise TypeError("name must be a string")
        self._name = name
        self.keys, self.vals, self.shs, self.in_names = [], [], [], []

    def add(self, key, vals, shorthand=None, in_name=False):
        """Add a parameter KEY with one value or a list of values VALS.

        SHORTHAND replaces KEY in the directory name. IN_NAME=True puts KEY in
        the name also when it has only one value. A list holds several values:
        give one list-valued value as [[64, 64]].
        """
        if not isinstance(key, str):
            raise TypeError("key must be a string")
        if key in self.keys:
            raise ValueError(f"{key!r} is already in the grid")
        if not isinstance(vals, list):
            vals = [vals]
        if not vals:
            raise ValueError(f"{key!r} has no values")
        if shorthand is None and DEFAULT_SHORTHAND:
            shorthand = default_shorthand(key)
        self.keys.append(key)
        self.vals.append(vals)
        self.shs.append(shorthand)
        self.in_names.append(in_name)

    def __len__(self):
        n = 1
        for v in self.vals:
            n *= len(v)
        return n

    def print(self):
        print(LINE)
        print(f"ExperimentGrid [{self._name}] runs over parameters:\n")
        for k, v, sh in zip(self.keys, self.vals, self.shs):
            print(f" {k:<40} {'[' + sh + ']' if sh is not None else ''}")
            for val in v:
                print(f"\t{convert_json(val)}")
        n_seeds = len(self.vals[self.keys.index("seed")]) if "seed" in self.keys else 1
        print(f"\n {'Variants, counting seeds:':<40} {len(self)}")
        print(f" {'Variants, not counting seeds:':<40} {len(self) // n_seeds}")
        print(LINE, flush=True)

    def variant_name(self, flat):
        """Grid name + "_" + shorthand + value for each parameter with several values.

        The seed never enters the name: all seeds of one variant share it.
        """
        name = self._name
        for key, vals, sh, in_name in zip(self.keys, self.vals, self.shs, self.in_names):
            if key == "seed" or not (len(vals) > 1 or in_name):
                continue
            param = valid_str(sh if sh is not None else key)
            if all_bools(vals):
                name += f"_{param}" if flat[key] else ""
            else:
                name += f"_{param}{valid_str(flat[key])}"
        return name.lstrip("_")

    def flat_variants(self):
        """All combinations, the first key changes slowest. Keys keep their colons."""
        return [dict(zip(self.keys, combo)) for combo in itertools.product(*self.vals)]

    def variants(self):
        """All combinations as nested dicts: "a:b" becomes {"a": {"b": ...}}."""
        return [unflatten(v) for v in self.flat_variants()]

    def experiments(self, data_dir=None, datestamp=False, now=None):
        """One dict per experiment: exp_name, seed, output_dir, kwargs (nested)."""
        now = time.localtime() if now is None else now
        out = []
        for flat in self.flat_variants():
            exp_name = self.variant_name(flat)
            if not exp_name:
                raise ValueError("the grid has no name and no parameter with several values")
            seed = flat.get("seed", 0)
            kwargs = unflatten({k: v for k, v in flat.items() if k != "seed"})
            logger_kwargs = setup_logger_kwargs(exp_name, seed, data_dir, datestamp, now)
            out.append(dict(exp_name=exp_name, seed=seed,
                            output_dir=logger_kwargs["output_dir"], kwargs=kwargs))
        dirs = [e["output_dir"] for e in out]
        if len(set(dirs)) != len(dirs):
            raise ValueError("two experiments share one output directory. "
                             "Give distinct shorthands, or values with distinct names.")
        return out

    def run(self, thunk, num_cpu=1, data_dir=None, datestamp=False,
            backend="local", sbatch_args=""):
        """Run every experiment of the grid with THUNK.

        backend="local": in series, one fresh Python process per experiment.
        backend="slurm": one Slurm array task per experiment, in parallel.
        Returns the manifest path (local) or the Slurm job id (slurm).
        """
        if backend not in ("local", "slurm"):
            raise ValueError("backend must be 'local' or 'slurm'")
        self.print()
        now = time.localtime()
        experiments = self.experiments(data_dir, datestamp, now)
        names = sorted({e["exp_name"] for e in experiments})
        print("Preparing to run the following experiments...\n")
        print("\n".join(names) + "\n" + LINE, flush=True)
        wait_before_launch(WAIT_BEFORE_LAUNCH)

        manifest = write_manifest(self._name, thunk, experiments, num_cpu, data_dir, now)
        print(f"[grid] manifest: {manifest}", flush=True)
        if backend == "slurm":
            return submit_slurm(manifest, len(experiments), num_cpu, sbatch_args)
        for index in range(len(experiments)):
            run_local(manifest, index)
        return manifest


def wait_before_launch(seconds):
    if seconds <= 0:
        return
    print("Launch delayed to give you a few seconds to review your experiments.\n"
          "Press Ctrl+C to stop. Set WAIT_BEFORE_LAUNCH in experiments/user_config.py.")
    for left in range(int(seconds), 0, -1):
        print(f"\rLaunching in {left} s ", end="", flush=True)
        time.sleep(1)
    print()


# ------------------------------------------------------- the two backends


def write_manifest(grid_name, thunk, experiments, num_cpu, data_dir=None, now=None):
    """Write the grid to DATA_DIR/_grids/<time>-<grid name>.json and return the path.

    Each process (local or a Slurm task) reads its experiment from this file.
    """
    now = time.localtime() if now is None else now
    folder = Path(data_dir or DEFAULT_DATA_DIR) / "_grids"
    folder.mkdir(parents=True, exist_ok=True)
    stem = time.strftime("%Y-%m-%d_%H-%M-%S-", now) + (grid_name or "grid")
    path = folder / f"{stem}.json"
    n = 1
    while path.exists():
        path = folder / f"{stem}-{n}.json"
        n += 1
    manifest = dict(grid=grid_name, thunk=callable_ref(thunk), num_cpu=num_cpu,
                    experiments=[{**e, "kwargs": encode_value(e["kwargs"])} for e in experiments])
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return path


def run_local(manifest, index):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(RL_DIR), env.get("PYTHONPATH")]))
    cmd = [sys.executable, "-m", "experiments.run_entrypoint", str(manifest), str(index)]
    subprocess.run(cmd, cwd=RL_DIR, env=env, check=True)


def sbatch_command(manifest, n_experiments, num_cpu=1, sbatch_args=""):
    """The sbatch call: one array task per experiment, indices 0 to N-1.

    IMV_CPU_PARTITION sets the partition. Without it, Slurm uses its default partition.
    The logs go to log_dir(). The options of sbatch_args come later, thus they win.
    IMV_CPU_PARTITION and IMV_LOGS come from the shell. "source tools/env.sh" sets them from your site file.
    """
    cmd = ["sbatch", f"--array=0-{n_experiments - 1}"]
    if num_cpu != "auto":
        cmd.append(f"--cpus-per-task={int(num_cpu)}")
    partition = os.environ.get("IMV_CPU_PARTITION")
    if partition:
        cmd.append(f"--partition={partition}")
    logs = log_dir()
    cmd += [f"--output={logs}/%x_%A_%a.out", f"--error={logs}/%x_%A_%a.err"]
    cmd += shlex.split(sbatch_args)
    cmd += [f"--export=ALL,MANIFEST={manifest}", str(SLURM_SCRIPT)]
    return cmd


def log_dir():
    """Folder of the Slurm logs: IMV_LOGS (see tools/site.example.sh), default logs/.

    A relative folder starts at the repository root, the directory that submits the job.
    """
    return Path(os.environ.get("IMV_LOGS") or "logs").expanduser()


def submit_slurm(manifest, n_experiments, num_cpu=1, sbatch_args=""):
    cmd = sbatch_command(manifest, n_experiments, num_cpu, sbatch_args)
    logs = REPO_ROOT / log_dir()
    logs.mkdir(parents=True, exist_ok=True)  # Slurm does not create the folder of --output
    print("[grid] " + " ".join(shlex.quote(c) for c in cmd))
    result = subprocess.run(cmd, cwd=REPO_ROOT, check=True, capture_output=True, text=True)
    print(result.stdout.strip())
    match = re.search(r"Submitted batch job (\d+)", result.stdout)
    job_id = match.group(1) if match else None
    if job_id:
        print(f"[grid] watch: squeue -j {job_id}")
        print(f"[grid] logs:  {logs}/rl_grid_{job_id}_<task>.out")
    return job_id
