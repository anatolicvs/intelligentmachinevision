"""Tests of lesson 13 (ours). They run against solution.py, or against exercise.py with PAI_TARGET=exercise.

Oracles: the generator of the synthetic dataset (helpers.scripted_episode with the same seed), pyarrow.dataset as a
second reader, the meta/stats.json files that LeRobot wrote, the metadata of the downloaded course datasets, and
the camera maps of the course pages S2R 10 and S2R 11.
Data: `check.py fetch --lesson 13`. Two datasets have no license tag; they live in the private copy (marker private).
"""

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from physical_ai import course

helpers = course.sibling(__file__, "helpers")
CONTRACT = helpers.SO101_CONTRACT


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    return helpers.make_dataset(tmp_path_factory.mktemp("l13") / "sim", episodes=6, per_file=4, seed=7)


def need(name: str):
    """The folder of a downloaded dataset; skip (fail in strict mode) if it is not there."""
    path = helpers.dataset_dir(name)
    if not (path / "meta" / "info.json").is_file():
        pytest.skip(f"missing dataset {name}: run check.py fetch --lesson 13")
    return path


def vectors(table: pa.Table, key: str) -> np.ndarray:
    return np.stack(table.column(key).to_numpy(zero_copy_only=False)).astype(np.float64)


# ---------------------------------------------------------------- Ex 1: the v3.0 layout
def test_ex1_read_v3_recovers_the_generated_episodes(mod, synthetic):
    ds = mod.read_v3(synthetic)
    rng = np.random.default_rng(7)
    want = [helpers.scripted_episode(rng) for _ in range(6)]
    assert [e["episode_index"] for e in ds["episodes"]] == list(range(6))
    assert [e["length"] for e in ds["episodes"]] == [len(a) for a, _ in want]
    assert ds["data"].num_rows == ds["info"]["total_frames"] == sum(len(a) for a, _ in want)
    assert ds["tasks"] == {0: helpers.TASK_SIM}
    assert sorted({e["file"] for e in ds["episodes"]}) == [0, 1]        # several episodes in one file
    for i, (action, state) in enumerate(want):
        rows = mod.episode_table(ds, i)
        assert np.array_equal(vectors(rows, "action"), action.astype(np.float64))
        assert np.array_equal(vectors(rows, "observation.state"), state.astype(np.float64))
        assert rows.column("frame_index").to_pylist() == list(range(len(action)))


def test_ex1_a_second_reader_sees_the_same_table(mod, synthetic):
    import pyarrow.dataset as pds
    ours = mod.read_v3(synthetic)["data"]
    other = pds.dataset(synthetic / "data", format="parquet").to_table().sort_by("index")
    assert ours.equals(other)


def test_ex1_split_v21_concatenates_to_the_v3_table(mod, synthetic, tmp_path):
    files = mod.split_v21(synthetic, tmp_path / "v21")
    assert [f.name for f in files] == [f"episode_{i:06d}.parquet" for i in range(6)]
    assert pa.concat_tables([pq.read_table(f) for f in files]).equals(mod.read_v3(synthetic)["data"])
    info = json.loads((tmp_path / "v21" / "meta" / "info.json").read_text())
    assert info["codebase_version"] == "v2.1" and "{episode_index:06d}" in info["data_path"]
    lines = (tmp_path / "v21" / "meta" / "episodes.jsonl").read_text().splitlines()
    assert [json.loads(x)["length"] for x in lines] == [pq.read_metadata(f).num_rows for f in files]
    assert json.loads((tmp_path / "v21" / "meta" / "tasks.jsonl").read_text()) == {"task_index": 0,
                                                                                      "task": helpers.TASK_SIM}


@pytest.mark.data("lesson13/pusht")
def test_ex1_pusht_has_206_episodes_and_25650_frames(mod, tmp_path):
    ds = mod.read_v3(need("pusht"))
    assert len(ds["episodes"]) == ds["info"]["total_episodes"] == 206
    assert ds["data"].num_rows == ds["info"]["total_frames"] == 25650
    assert sum(e["length"] for e in ds["episodes"]) == 25650
    files = mod.split_v21(need("pusht"), tmp_path / "v21")
    assert len(files) == 206 and pa.concat_tables([pq.read_table(f) for f in files]).equals(ds["data"])


@pytest.mark.private
def test_ex1_one_file_for_each_episode_is_v3_too(mod):
    """rack_left stores each of its 75 episodes in its own data file; the index still finds every row."""
    ds = mod.read_v3(need("rack_left"))
    assert len({(e["chunk"], e["file"]) for e in ds["episodes"]}) == len(ds["episodes"]) == 75
    for e in ds["episodes"][::15]:
        assert set(mod.episode_table(ds, e["episode_index"]).column("episode_index").to_pylist()) == {
            e["episode_index"]}


# ---------------------------------------------------------------- Ex 2: the contract
def test_ex2_recompute_stats_matches_numpy_and_the_written_file(mod, synthetic):
    ds = mod.read_v3(synthetic)
    got = mod.recompute_stats(ds["data"], ["observation.state", "action"])
    written = json.loads((synthetic / "meta" / "stats.json").read_text())
    for key in ("observation.state", "action"):
        for stat in ("min", "max", "mean", "std"):
            assert np.allclose(got[key][stat], written[key][stat], rtol=1e-12, atol=1e-12), (key, stat)
        assert got[key]["count"] == written[key]["count"]


@pytest.mark.data("lesson13/pusht", "lesson13/real_50", "lesson13/augment_02", "lesson13/cosmos_70")
@pytest.mark.parametrize("name", ["pusht", "real_50", "augment_02", "cosmos_70"])
def test_ex2_recompute_stats_matches_lerobot(mod, name):
    """meta/stats.json of each dataset comes from LeRobot itself: within 1e-4 relative."""
    root = need(name)
    ds = mod.read_v3(root)
    written = json.loads((root / "meta" / "stats.json").read_text())
    got = mod.recompute_stats(ds["data"], ["observation.state", "action"])
    for key in got:
        for stat in ("min", "max", "mean", "std"):
            assert np.allclose(got[key][stat], written[key][stat], rtol=1e-4, atol=1e-6), (name, key, stat)
        assert got[key]["count"] == written[key]["count"]


def test_ex2_the_valid_dataset_keeps_the_contract(mod, synthetic):
    assert mod.validate(synthetic, CONTRACT) == []


@pytest.mark.parametrize("kind", helpers.MUTATIONS)
def test_ex2_each_mutation_breaks_its_own_rule(mod, synthetic, tmp_path, kind):
    broken = helpers.mutate(synthetic, tmp_path / kind, kind)
    problems = mod.validate(broken, CONTRACT)
    assert {p.split(":")[0] for p in problems} == {kind}, problems


@pytest.mark.data("lesson13/real_50", "lesson13/real_2", "lesson13/augment_02", "lesson13/cosmos_70")
def test_ex2_the_downloaded_datasets_against_the_sim_contract(mod):
    names = ("real_50", "real_2", "augment_02", "cosmos_70")
    rules = {name: sorted({p.split(":")[0] for p in mod.validate(need(name), CONTRACT)}) for name in names}
    assert rules == {"real_50": ["camera", "task"], "real_2": ["robot_type", "task"],
                     "augment_02": ["episodes"], "cosmos_70": ["episodes"]}
    assert any("74 data files" in p for p in mod.validate(need("augment_02"), CONTRACT))
    assert any(p.startswith("episodes: 60 episodes") for p in mod.validate(need("cosmos_70"), CONTRACT))


@pytest.mark.private
def test_ex2_the_private_datasets_against_the_sim_contract(mod):
    """rack_left keeps the contract. sim_and_real adds the real task words, and its index names 74 data files
    of rack_left that the merged dataset does not have (one file holds all rows).
    """
    assert mod.validate(need("rack_left"), CONTRACT) == []
    problems = mod.validate(need("sim_and_real"), CONTRACT)
    assert sorted({p.split(":")[0] for p in problems}) == ["episodes", "task"]
    assert any("74 data files" in p for p in problems)


# ---------------------------------------------------------------- Ex 3: the schema diff
def test_ex3_schema_diff_names_the_broken_fields(mod, synthetic, tmp_path):
    a = mod.read_v3(synthetic)
    assert mod.schema_diff(a, a) == {}
    cam = mod.read_v3(helpers.mutate(synthetic, tmp_path / "camera", "camera"))
    assert mod.schema_diff(a, cam) == {"cameras": (sorted(helpers.SIM_CAMERAS), sorted(
        ["observation.images.external_D455", "observation.images.wrist"]))}
    task = mod.read_v3(helpers.mutate(synthetic, tmp_path / "task", "task"))
    assert mod.schema_diff(a, task) == {"tasks": ([helpers.TASK_SIM], [helpers.TASK_REAL])}
    fixed = dict(cam, info=mod.rename_cameras(cam["info"], {"wrist": "ego"}))
    assert mod.schema_diff(a, fixed) == {}
    assert "observation.images.wrist" in cam["info"]["features"]          # the argument stays unchanged


def test_ex3_the_course_camera_maps_swap_the_inputs(mod):
    """S2R 10 trains with front <- ego, wrist <- external_D455. S2R 11 evaluates with ego -> wrist,
    external_D455 -> front. Each input of the policy sees the other camera in evaluation.
    """
    train = {"front": "ego", "wrist": "external_D455"}
    evaluate = {"external_D455": "front", "ego": "wrist"}
    feeds = mod.camera_feeds(train, evaluate)
    assert feeds == {"front": ("ego", "external_D455"), "wrist": ("external_D455", "ego")}
    assert all(t != e for t, e in feeds.values())
    same = mod.camera_feeds({"front": "external_D455", "wrist": "ego"}, evaluate)
    assert all(t == e for t, e in same.values())
    assert mod.camera_feeds({"front": "ego"}, {}) == {"front": ("ego", None)}


@pytest.mark.private
@pytest.mark.data("lesson13/real_50", "lesson13/augment_02", "lesson13/cosmos_70")
def test_ex3_the_five_course_datasets(mod):
    ds = {name: mod.read_v3(need(name)) for name in helpers.COURSE}
    assert [len(ds[n]["episodes"]) for n in helpers.COURSE] == [75, 80, 49, 82, 145]
    base = ds["rack_left"]
    assert mod.schema_diff(base, ds["sim_and_real"]) == {"tasks": ([helpers.TASK_SIM],
                                                                   [helpers.TASK_SIM, helpers.TASK_REAL])}
    real = mod.schema_diff(base, ds["real_50"])
    assert set(real) == {"cameras", "tasks"} and real["cameras"][1] == ["observation.images.front",
                                                                          "observation.images.wrist"]
    renamed = dict(ds["real_50"], info=mod.rename_cameras(ds["real_50"]["info"],
                                                         {"wrist": "ego", "front": "external_D455"}))
    assert set(mod.schema_diff(base, renamed)) == {"tasks"}
    assert mod.schema_diff(base, ds["augment_02"]) == {} and mod.schema_diff(base, ds["cosmos_70"]) == {}


# ---------------------------------------------------------------- Extension: trajectory hashes
def test_ext_trajectory_hash_finds_a_copied_episode(mod, synthetic, tmp_path):
    ds = mod.read_v3(synthetic)
    a = vectors(mod.episode_table(ds, 1), "action")
    assert mod.trajectory_hash(a) == mod.trajectory_hash(a.copy())
    assert mod.trajectory_hash(a) != mod.trajectory_hash(a[:-1])
    b = a.copy()
    b[10, 2] += 1e-3
    assert mod.trajectory_hash(a) != mod.trajectory_hash(b)
    groups = mod.distinct_trajectories(ds)
    assert sorted(len(v) for v in groups.values()) == [1] * 6


@pytest.mark.private
@pytest.mark.data("lesson13/augment_02", "lesson13/cosmos_70", "lesson13/real_2")
def test_ext_seventy_cosmos_episodes_hold_seven_trajectories(mod):
    base = mod.distinct_trajectories(mod.read_v3(need("rack_left")))
    aug = mod.read_v3(need("augment_02"))
    cos = mod.read_v3(need("cosmos_70"))
    groups = mod.distinct_trajectories(cos)
    extra = {h: v for h, v in groups.items() if h not in base}
    assert len(groups) == 82 and len(extra) == 7 and sorted(len(v) for v in extra.values()) == [10] * 7
    assert set(extra) == set(mod.distinct_trajectories(aug)) - set(base)
    assert aug["data"].num_rows - 18250 == 2074 and cos["data"].num_rows - 18250 == 20740 == 10 * 2074
    sim_real = mod.distinct_trajectories(mod.read_v3(need("sim_and_real")))
    real = mod.distinct_trajectories(mod.read_v3(need("real_2")))
    assert set(real) <= set(sim_real) and len(set(sim_real) - set(base)) == 5
