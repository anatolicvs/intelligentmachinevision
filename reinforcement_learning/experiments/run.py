"""Launch an algorithm from the command line, over a grid of hyperparameters.

    cd reinforcement_learning
    python -m experiments.run ALGO [--flag VALUE [VALUE ...]] ...
    python -m experiments.run ALGO --help
    python -m experiments.run plot LOGDIR ...

Example (12 experiments: 2 clip values x 2 network sizes x 3 seeds):

    python -m experiments.run ppo --exp_name ppo_so100 --clip_ratio 0.1 0.2 \\
        "--hid[h]" "[32,32]" "[64,32]" --act torch.nn.Tanh --seed 0 10 20 --dt

Rules (Spinning Up, page "Running Experiments"):
- Each --kwarg is a keyword argument of the algorithm function.
- Each value passes through eval(): "0.1" -> 0.1, "[32,32]" -> [32, 32],
  "torch.nn.Tanh" -> the class. Text that eval() rejects stays a string.
- Several values after one flag: one experiment for each combination.
- A flag without a value is True. --key:sub VALUE sets key=dict(sub=VALUE).
- --flag[sh] sets the shorthand "sh" for the directory names.
Ours: --backend local|slurm and --sbatch_args "...". Spinning Up has no Slurm.
"""

import inspect
import sys

from .run_utils import ExperimentGrid
from .user_config import DEFAULT_BACKEND

# Shortcut flag -> true name (the SUBSTITUTIONS of spinup/run.py).
SUBSTITUTIONS = {
    "env": "env_name",
    "hid": "ac_kwargs:hidden_sizes",
    "act": "ac_kwargs:activation",
    "cpu": "num_cpu",
    "dt": "datestamp",
}
# Config flags: one value each, they go to ExperimentGrid.run(), not to the algorithm.
RUN_KEYS = ["num_cpu", "data_dir", "datestamp", "backend", "sbatch_args"]


class LaunchError(ValueError):
    pass


def parse_value(text):
    """eval() the text. On failure keep the text. "torch" names import torch first."""
    namespace = {}
    if "torch" in text:
        import torch
        namespace["torch"] = torch
    try:
        return eval(text, namespace)  # noqa: S307 - same rule as spinup/run.py
    except Exception:
        return text


def resolve_algo(name):
    """'ppo', 'ppo_pytorch' -> ('ppo', thunk). 'ppo_tf1' -> LaunchError."""
    from .algos import ALGOS  # imports torch: keep it out of parse_args()
    base = name
    for suffix in ("_pytorch", "_tf1"):
        if name.endswith(suffix):
            base = name[: -len(suffix)]
            if suffix == "_tf1":
                raise LaunchError(f"{name}: this repository has no TensorFlow. Use {base} or {base}_pytorch.")
    if base not in ALGOS:
        raise LaunchError(f"unknown algorithm {name!r}. Choose one of: {', '.join(sorted(ALGOS))}.")
    if DEFAULT_BACKEND.get(base, "pytorch") != "pytorch":
        raise LaunchError(f"DEFAULT_BACKEND[{base!r}] must be 'pytorch' in this repository.")
    return base, ALGOS[base]


def parse_args(algo, args):
    """Return (exp_name, {key: [values]}, {key: shorthand}, run_kwargs)."""
    arg_dict = {}
    key = None
    for token in args:
        if key == "sbatch_args" and not arg_dict[key]:
            arg_dict[key].append(token)  # verbatim: "--time=01:00:00" is no flag here
        elif token.startswith("--"):
            key = token[2:]
            if key in arg_dict:
                raise LaunchError(f"--{key} appears twice")
            arg_dict[key] = []
        elif key is None:
            raise LaunchError(f"the first argument after the algorithm must be a flag, not {token!r}")
        else:
            arg_dict[key].append(parse_value(token))
    for values in arg_dict.values():
        if not values:
            values.append(True)  # a flag without a value

    shorthands = {}
    for k in list(arg_dict):
        p1, p2 = k.find("["), k.find("]")
        if p1 >= 0 and p2 > p1:
            arg_dict[k[:p1]] = arg_dict.pop(k)
            shorthands[k[:p1]] = k[p1 + 1:p2]

    for short, true_name in SUBSTITUTIONS.items():
        if short in arg_dict:
            if true_name in arg_dict:
                raise LaunchError(f"give --{short} or --{true_name}, not both")
            arg_dict[true_name] = arg_dict.pop(short)
        if short in shorthands:
            shorthands[true_name] = shorthands.pop(short)

    run_kwargs = {}
    for k in RUN_KEYS + ["exp_name"]:
        if k in arg_dict:
            values = arg_dict.pop(k)
            if len(values) != 1:
                raise LaunchError(f"--{k} takes one value, not {len(values)}")
            run_kwargs[k] = values[0]
    exp_name = str(run_kwargs.pop("exp_name", "cmd_" + algo))
    if "data_dir" in run_kwargs:
        run_kwargs["data_dir"] = str(run_kwargs["data_dir"])
    return exp_name, arg_dict, shorthands, run_kwargs


def check_kwargs(thunk, arg_dict):
    """Stop before the launch if a flag is no argument of the algorithm."""
    params = inspect.signature(thunk).parameters
    names = set(params) | {"env_name"}
    if any(p.kind is p.VAR_KEYWORD for p in params.values()):
        return
    unknown = sorted({k.split(":")[0] for k in arg_dict} - names)
    if unknown:
        raise LaunchError(f"{thunk.__name__}() has no argument {', '.join(unknown)}. "
                          f"Run: python -m experiments.run {thunk.__name__} --help")
    if "env_name" in arg_dict:
        import gymnasium
        for env_name in arg_dict["env_name"]:
            if env_name not in gymnasium.registry:
                raise LaunchError(f"environment {env_name!r} is not in the Gymnasium registry")


def build_grid(exp_name, arg_dict, shorthands):
    eg = ExperimentGrid(name=exp_name)
    for k, values in arg_dict.items():
        eg.add(k, values, shorthand=shorthands.get(k))
    return eg


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    if argv[0] == "plot":
        from .plot import main as plot_main
        return plot_main(argv[1:])
    try:
        algo, thunk = resolve_algo(argv[0])
        if any(a in ("-h", "--help") for a in argv[1:]):
            print(f"{algo}{inspect.signature(thunk)}\n\n{inspect.getdoc(thunk)}")
            return 0
        exp_name, arg_dict, shorthands, run_kwargs = parse_args(algo, argv[1:])
        check_kwargs(thunk, arg_dict)
        eg = build_grid(exp_name, arg_dict, shorthands)
        eg.run(thunk, **run_kwargs)
    except LaunchError as err:
        print(f"[experiments.run] {err}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
