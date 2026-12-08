"""Tests of the experiment launcher. Each test checks one rule of the lesson.

Run (from the repository root):
    cd reinforcement_learning && pixi run --frozen python -m pytest experiments/tests -q
CPU only. The DQN test trains 400 CartPole steps. All other tests train nothing.
"""

import json
import math
import os
import sys
import time
from pathlib import Path

import pytest

RL_DIR = Path(__file__).resolve().parents[2]
if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))

from experiments import plot, run, run_utils  # noqa: E402
from experiments.logx import ProgressLogger, read_progress, save_config  # noqa: E402
from experiments.run_utils import (  # noqa: E402
    ExperimentGrid,
    call_experiment,
    decode_value,
    default_shorthand,
    encode_value,
    setup_logger_kwargs,
    unflatten,
    valid_str,
)

NOW = time.strptime("2026-11-28 09:05:07", "%Y-%m-%d %H:%M:%S")


def tanh():  # stand-ins for tf.nn.tanh and tf.nn.relu: only __name__ matters
    pass


def relu():
    pass


def fake_thunk(seed=0, lr=1e-3, ac_kwargs=None, epochs=3, logger_kwargs=None):
    """A thunk that trains nothing: return = seed + 10 * lr * epoch."""
    with ProgressLogger(logger_kwargs["output_dir"]) as logger:
        for epoch in range(1, epochs + 1):
            logger.log(Epoch=epoch, TotalEnvInteracts=100 * epoch, AverageEpRet=seed + 10 * lr * epoch)


# ------------------------------------------------------------ grid expansion


def test_grid_size_is_the_product_of_the_value_counts():
    eg = ExperimentGrid("ppo_ant")
    eg.add("seed", [0, 10, 20])
    eg.add("clip_ratio", [0.1, 0.2])
    eg.add("ac_kwargs:hidden_sizes", [[32, 32], [64, 32]], "h")
    eg.add("epochs", 10)  # one value: no new combinations
    assert len(eg) == 3 * 2 * 2 * 1
    assert len(eg.flat_variants()) == 12
    assert len({e["output_dir"] for e in eg.experiments(now=NOW)}) == 12


def test_first_key_changes_slowest():
    eg = ExperimentGrid("g")
    eg.add("a", [1, 2])
    eg.add("b", [3, 4])
    assert [(v["a"], v["b"]) for v in eg.flat_variants()] == [(1, 3), (1, 4), (2, 3), (2, 4)]


def test_colon_keys_become_nested_dicts():
    flat = {"ac_kwargs:hidden_sizes": [64], "ac_kwargs:activation": "relu", "lr": 0.1}
    assert unflatten(flat) == {"ac_kwargs": {"hidden_sizes": [64], "activation": "relu"}, "lr": 0.1}
    assert unflatten({"a:b:c": 1}) == {"a": {"b": {"c": 1}}}
    with pytest.raises(ValueError):
        unflatten({"a": 1, "a:b": 2})


def test_a_single_list_value_needs_its_own_list():
    eg = ExperimentGrid("g")
    eg.add("hid", [64, 64])      # two values: 64 and 64
    eg.add("hid2", [[64, 64]])   # one value: the list [64, 64]
    assert eg.vals == [[64, 64], [[64, 64]]]


# ------------------------------------------------------------ naming scheme


def test_default_shorthand_matches_the_page():
    assert default_shorthand("clip_ratio") == "cli"
    assert default_shorthand("ac_kwargs:activation") == "ac-act"
    assert default_shorthand("steps_per_epoch") == "ste"


def test_valid_str():
    assert valid_str(0.1) == "0-1"
    assert valid_str([32, 32]) == "32-32"
    assert valid_str(relu) == "relu"
    assert valid_str("CartPole-v1") == "cartpole-v1"


def test_suffixes_of_the_page_example():
    # python -m spinup.run ddpg_tf1 --env Hopper-v2 --hid[h] [300] [128,128] --act tf.nn.tanh tf.nn.relu
    eg = ExperimentGrid("")
    eg.add("ac_kwargs:hidden_sizes", [[300], [128, 128]], "h")
    eg.add("ac_kwargs:activation", [tanh, relu])
    names = {"_" + eg.variant_name(v) for v in eg.flat_variants()}
    assert names == {"_h128-128_ac-actrelu", "_h128-128_ac-acttanh",
                     "_h300_ac-actrelu", "_h300_ac-acttanh"}


def test_seed_never_enters_the_variant_name():
    eg = ExperimentGrid("walker")
    eg.add("seed", [0, 10, 20])
    exps = eg.experiments(data_dir="/d", now=NOW)
    assert {e["exp_name"] for e in exps} == {"walker"}
    assert [e["output_dir"] for e in exps] == [f"/d/walker/walker_s{s}" for s in (0, 10, 20)]


def test_in_name_and_empty_shorthand_as_in_the_bench_example():
    eg = ExperimentGrid("ppo-pyt-bench")
    eg.add("env_name", "CartPole-v0", "", True)
    eg.add("seed", [0, 10])
    eg.add("ac_kwargs:hidden_sizes", [(32,), (64, 64)], "hid")
    eg.add("ac_kwargs:activation", [tanh, relu], "")
    names = {e["exp_name"] for e in eg.experiments(now=NOW)}
    assert "ppo-pyt-bench_cartpole-v0_hid32_tanh" in names
    assert "ppo-pyt-bench_cartpole-v0_hid64-64_relu" in names
    assert len(names) == 4


def test_boolean_parameter_appears_only_when_true():
    eg = ExperimentGrid("g")
    eg.add("norm", [True, False])
    assert sorted(eg.variant_name(v) for v in eg.flat_variants()) == ["g", "g_nor"]


def test_two_variants_with_one_directory_are_an_error():
    eg = ExperimentGrid("g")
    eg.add("x", [0.1, "0.1"])  # both give "x0-1"
    with pytest.raises(ValueError, match="same|share"):
        eg.experiments(now=NOW)


# --------------------------------------------------------------- datestamp


def test_directory_without_and_with_datestamp():
    plain = setup_logger_kwargs("exp", seed=3, data_dir="/d", now=NOW)
    assert plain["output_dir"] == "/d/exp/exp_s3"
    stamped = setup_logger_kwargs("exp", seed=3, data_dir="/d", datestamp=True, now=NOW)
    assert stamped["output_dir"] == "/d/2026-11-28_exp/2026-11-28_09-05-07-exp_s3"
    assert setup_logger_kwargs("exp", data_dir="/d", now=NOW)["output_dir"] == "/d/exp"


def test_force_datestamp_and_default_data_dir(monkeypatch):
    monkeypatch.setattr(run_utils, "FORCE_DATESTAMP", True)
    monkeypatch.setattr(run_utils, "DEFAULT_DATA_DIR", "/default")
    out = setup_logger_kwargs("exp", seed=0, now=NOW)["output_dir"]
    assert out == "/default/2026-11-28_exp/2026-11-28_09-05-07-exp_s0"


def test_quickstart_example_of_the_page():
    # ppo --exp_name ppo_ant --clip_ratio 0.1 0.2 --hid[h] [32,32] [64,32] --seed 0 10 20 --dt
    args = ["--exp_name", "ppo_ant", "--clip_ratio", "0.1", "0.2", "--hid[h]", "[32,32]", "[64,32]",
            "--seed", "0", "10", "20", "--dt", "--data_dir", "path/to/data"]
    exp_name, arg_dict, shorthands, run_kwargs = run.parse_args("ppo", args)
    eg = run.build_grid(exp_name, arg_dict, shorthands)
    dirs = {e["output_dir"] for e in eg.experiments(run_kwargs["data_dir"], run_kwargs["datestamp"], NOW)}
    assert len(dirs) == 12
    assert ("path/to/data/2026-11-28_ppo_ant_cli0-1_h32-32/"
            "2026-11-28_09-05-07-ppo_ant_cli0-1_h32-32_s10") in dirs


# ----------------------------------------------------------- value parsing


@pytest.mark.parametrize("text, value", [
    ("0.1", 0.1), ("10", 10), ("1e-3", 1e-3), ("[32,32]", [32, 32]), ("(64,)", (64,)),
    ("True", True), ("dict(a=1)", {"a": 1}), ("CartPole-v1", "CartPole-v1"), ("relu", "relu"),
])
def test_values_pass_through_eval(text, value):
    assert run.parse_value(text) == value


def test_parse_args_applies_the_page_rules():
    args = ["--env", "CartPole-v1", "--hid[h]", "[32]", "[64,64]", "--act", "relu",
            "--cpu", "2", "--dt", "--ac_kwargs:extra", "3", "--sbatch_args", "--time=00:30:00"]
    exp_name, arg_dict, shorthands, run_kwargs = run.parse_args("dqn", args)
    assert exp_name == "cmd_dqn"                                   # default name
    assert arg_dict["env_name"] == ["CartPole-v1"]                 # --env -> env_name
    assert arg_dict["ac_kwargs:hidden_sizes"] == [[32], [64, 64]]  # --hid -> ac_kwargs:hidden_sizes
    assert arg_dict["ac_kwargs:activation"] == ["relu"]            # --act
    assert arg_dict["ac_kwargs:extra"] == [3]                      # --key:sub
    assert shorthands == {"ac_kwargs:hidden_sizes": "h"}
    assert run_kwargs == {"num_cpu": 2, "datestamp": True, "sbatch_args": "--time=00:30:00"}


@pytest.mark.parametrize("args", [
    ["0.1"],                                  # no flag first
    ["--exp_name", "a", "b"],                 # two names
    ["--cpu", "1", "2"],                      # two CPU counts
    ["--seed", "0", "--seed", "1"],           # one flag twice
    ["--env", "A", "--env_name", "B"],        # shortcut and true name
])
def test_parse_args_rejects(args):
    with pytest.raises(run.LaunchError):
        run.parse_args("ppo", args)


# --------------------------------------------- files: config.json, progress.txt


def test_progress_and_config_files(tmp_path):
    with ProgressLogger(tmp_path) as logger:
        logger.log(Epoch=1, AverageEpRet=1.5)
        logger.log(Epoch=2, AverageEpRet=float("nan"))
        with pytest.raises(ValueError):
            logger.log(AverageEpRet=1.0, Epoch=3)  # other column order
    text = (tmp_path / "progress.txt").read_text().splitlines()
    assert text[0] == "Epoch\tAverageEpRet"
    data = read_progress(tmp_path / "progress.txt")
    assert data["Epoch"] == [1.0, 2.0] and math.isnan(data["AverageEpRet"][1])

    save_config({"act": relu, "hid": (64, 64), "nested": {"lr": 0.1}}, tmp_path)
    config = json.loads((tmp_path / "config.json").read_text())
    assert config == {"act": f"{__name__}:relu", "hid": [64, 64], "nested": {"lr": 0.1}}


def test_call_experiment_writes_full_config_and_converts_env_name(tmp_path):
    seen = {}

    def thunk(env_fn=None, seed=0, lr=0.5, logger_kwargs=None):
        seen.update(env_fn=env_fn, seed=seed)
        with ProgressLogger(logger_kwargs["output_dir"]) as logger:
            logger.log(Epoch=1)

    out = call_experiment("exp", thunk, seed=7, data_dir=str(tmp_path), env_name="CartPole-v1")
    assert out == str(tmp_path / "exp" / "exp_s7")
    assert seen["seed"] == 7 and seen["env_fn"].args == ("CartPole-v1",)
    config = json.loads((Path(out) / "config.json").read_text())
    assert config["lr"] == 0.5 and config["env_name"] == "CartPole-v1" and "env_fn" not in config
    assert config["exp_name"] == "exp" and config["seed"] == 7


def test_values_cross_the_process_boundary():
    value = {"activation": os.path.join, "hidden_sizes": (64, 64), "lr": 0.1}
    encoded = json.loads(json.dumps(encode_value(value)))
    assert decode_value(encoded) == {"activation": os.path.join, "hidden_sizes": [64, 64], "lr": 0.1}
    with pytest.raises(ValueError):
        encode_value(lambda: 0)


# ----------------------------------------------------------- the backends


def test_local_backend_runs_every_experiment(tmp_path, monkeypatch):
    monkeypatch.setattr(run_utils, "WAIT_BEFORE_LAUNCH", 0)
    eg = ExperimentGrid("fake")
    eg.add("seed", [0, 1])
    eg.add("lr", [0.1, 0.2])
    manifest = eg.run(fake_thunk, data_dir=str(tmp_path))
    assert json.loads(Path(manifest).read_text())["thunk"].endswith(":fake_thunk")
    runs = sorted(p.parent.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("progress.txt"))
    assert runs == ["fake_lr0-1/fake_lr0-1_s0", "fake_lr0-1/fake_lr0-1_s1",
                    "fake_lr0-2/fake_lr0-2_s0", "fake_lr0-2/fake_lr0-2_s1"]
    config = json.loads((tmp_path / "fake_lr0-2/fake_lr0-2_s1/config.json").read_text())
    assert config["epochs"] == 3 and config["lr"] == 0.2 and config["seed"] == 1


def test_sbatch_command_has_one_task_per_experiment(monkeypatch):
    monkeypatch.delenv("IMV_CPU_PARTITION", raising=False)
    monkeypatch.delenv("IMV_LOGS", raising=False)
    cmd = run_utils.sbatch_command("/d/_grids/g.json", 9, num_cpu=2, sbatch_args="--time=01:00:00 --mem 4G")
    assert cmd[:3] == ["sbatch", "--array=0-8", "--cpus-per-task=2"]
    assert cmd[3:5] == ["--output=logs/%x_%A_%a.out", "--error=logs/%x_%A_%a.err"]   # no partition option
    assert cmd[5:8] == ["--time=01:00:00", "--mem", "4G"]
    assert cmd[-2] == "--export=ALL,MANIFEST=/d/_grids/g.json"
    assert cmd[-1].endswith("slurms/rl_experiment_grid.sh") and Path(cmd[-1]).is_file()
    assert "--cpus-per-task" not in " ".join(run_utils.sbatch_command("m", 2, "auto"))


def test_sbatch_command_takes_partition_and_log_folder_from_the_site_file(monkeypatch):
    monkeypatch.setenv("IMV_CPU_PARTITION", "cpu")
    monkeypatch.setenv("IMV_LOGS", "/data/example/logs")
    cmd = run_utils.sbatch_command("m", 2, sbatch_args="--partition=other")
    assert cmd[2:6] == ["--cpus-per-task=1", "--partition=cpu",
                        "--output=/data/example/logs/%x_%A_%a.out", "--error=/data/example/logs/%x_%A_%a.err"]
    assert cmd[6] == "--partition=other"                             # --sbatch_args comes later, thus it wins


def test_num_cpu_auto():
    assert run_utils.resolve_num_cpu("auto") >= 1
    with pytest.raises(ValueError):
        run_utils.resolve_num_cpu(0)


# ----------------------------------------------------------- seed averaging


def test_seed_average_of_equal_and_unequal_x():
    x, mean, std, n = plot.seed_average([([0, 1, 2], [1, 2, 3]), ([0, 1, 2], [3, 4, 5])])
    assert list(x) == [0, 1, 2] and list(mean) == [2, 3, 4] and list(std) == [1, 1, 1] and n == 2
    x, mean, _, _ = plot.seed_average([([0, 2, 4], [0, 2, 4]), ([0, 1, 2, 3], [0, 1, 2, 3])])
    assert list(x) == [0, 2] and list(mean) == [0, 2]  # cut to the common range [0, 3]
    _, mean, _, _ = plot.seed_average([([0, 1], [1, float("nan")]), ([0, 1], [3, 5])])
    assert list(mean) == [2, 5]                         # NaN of one seed is skipped


def test_plot_groups_seeds_by_exp_name(tmp_path, monkeypatch):
    monkeypatch.setattr(run_utils, "WAIT_BEFORE_LAUNCH", 0)
    eg = ExperimentGrid("fake")
    eg.add("seed", [0, 10, 20])
    eg.add("lr", [0.1, 0.2])
    for e in eg.experiments(data_dir=str(tmp_path), now=NOW):
        call_experiment(e["exp_name"], fake_thunk, seed=e["seed"],
                        logger_kwargs=dict(output_dir=e["output_dir"]), **e["kwargs"])
    runs = plot.find_runs([str(tmp_path / "fake")])     # prefix: finds fake_lr0-1 and fake_lr0-2
    assert len(runs) == 6
    summary = plot.plot(runs, ["Performance"], out=str(tmp_path / "f.png"), last=1)
    assert (tmp_path / "f.png").stat().st_size > 0
    rows = {r["exp_name"]: r for r in summary}
    assert rows["fake_lr0-1"]["n_seeds"] == 3
    assert rows["fake_lr0-1"]["final_mean"] == pytest.approx(10 + 10 * 0.1 * 3)  # mean seed 10
    assert rows["fake_lr0-2"]["final_std"] == pytest.approx(math.sqrt(200 / 3))
    assert plot.find_runs([str(tmp_path / "fake")], exclude=["lr0-2"]) == [r for r in runs if "lr0-1" in r[0]]


# ------------------------------------------------- launching from scripts


def test_dqn_thunk_called_directly(tmp_path):
    import gymnasium as gym
    from experiments.algos import dqn

    dqn(env_fn=lambda: gym.make("CartPole-v1"), ac_kwargs=dict(hidden_sizes=[16]), seed=0,
        steps_per_epoch=200, epochs=2, minimal_size=50, batch_size=16, num_test_episodes=1,
        logger_kwargs=dict(output_dir=str(tmp_path)))
    data = read_progress(tmp_path / "progress.txt")
    assert data["Epoch"] == [1.0, 2.0] and data["TotalEnvInteracts"] == [200.0, 400.0]
    assert (tmp_path / "pyt_save" / "model.pt").is_file()


def test_cli_rejects_unknown_kwarg_and_tf1(capsys):
    assert run.main(["ppo", "--no_such_arg", "1"]) == 2
    assert "no argument no_such_arg" in capsys.readouterr().err
    with pytest.raises(run.LaunchError, match="TensorFlow"):
        run.resolve_algo("ppo_tf1")
    assert run.resolve_algo("ppo_pytorch")[0] == "ppo"
