"""Lesson 13: run all tasks and write the figures and figures/results.json (ours).

Usage (from the repository root; the lesson runs in the pixi environment "pai"):
  pixi run --frozen -e pora python physical_ai/check.py fetch --lesson 13                       # once, with internet
  pixi run --frozen -e pai python physical_ai/lesson13_lerobot_data/run.py                     # our solution
  pixi run --frozen -e pai python physical_ai/lesson13_lerobot_data/run.py --target exercise   # your exercise.py
  pixi run --frozen -e pai python physical_ai/lesson13_lerobot_data/run.py --quick             # synthetic only

Parts:
  1. Ex 1: the synthetic dataset (layout, split to v2.1), lerobot/pusht and the course datasets.
  2. Ex 2: the statistics against meta/stats.json; each dataset against the contract of the simulated task.
  3. Ex 3: the schema diff of the five course datasets against the simulated one; the camera maps of S2R 10, 11.
  4. Extension: distinct action trajectories of the augmented datasets.
A dataset that is not downloaded is left out; the results name the missing ones.
"""

from __future__ import annotations

import json
import pathlib
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from physical_ai import course  # noqa: E402

ORDER = ["rack_left", "sim_and_real", "real_2", "real_50", "augment_02", "cosmos_70", "pusht"]
RULES = ["fps", "robot_type", "camera", "joint", "dtype", "timestamp", "episodes", "task"]


def main() -> int:
    args = course.run_parser(__doc__).parse_args()
    target = course.target_name(args.target)
    mod = course.load(HERE, target)
    h = course.sibling(HERE, "helpers")
    from physical_ai.common import plots
    out = course.figures_dir(HERE, quick=args.quick, target=target)
    res: dict = {}

    # ---------------------------------------------------------------- Ex 1: the layout
    with tempfile.TemporaryDirectory() as tmp:
        root = h.make_dataset(pathlib.Path(tmp) / "sim", episodes=6, per_file=4, seed=7)
        ds = mod.read_v3(root)
        files = mod.split_v21(root, pathlib.Path(tmp) / "v21")
        import pyarrow as pa
        import pyarrow.parquet as pq
        res["synthetic"] = {
            "episodes": len(ds["episodes"]), "frames": ds["data"].num_rows,
            "data_files_v3": len(list((root / "data").rglob("*.parquet"))), "episode_files_v21": len(files),
            "v21_concat_equals_v3": bool(pa.concat_tables([pq.read_table(f) for f in files]).equals(ds["data"])),
            "contract_problems": mod.validate(root, h.SO101_CONTRACT),
            "mutations": {kind: sorted({p.split(":")[0] for p in mod.validate(
                h.mutate(root, pathlib.Path(tmp) / kind, kind), h.SO101_CONTRACT)}) for kind in h.MUTATIONS},
        }
    present = [n for n in ORDER if (h.dataset_dir(n) / "meta" / "info.json").is_file()] if not args.quick else []
    res["missing_datasets"] = [n for n in ORDER if n not in present]
    data = {n: mod.read_v3(h.dataset_dir(n)) for n in present}
    res["datasets"] = {}
    for n, d in data.items():
        lengths = np.array([e["length"] for e in d["episodes"]])
        res["datasets"][n] = dict(mod.summary(d), fps=d["info"]["fps"],
                                  files_on_disk=len(list((h.dataset_dir(n) / "data").rglob("*.parquet"))),
                                  files_in_index=len({(e["chunk"], e["file"]) for e in d["episodes"]}),
                                  length_mean_s=round(float(lengths.mean()) / d["info"]["fps"], 2),
                                  length_min=int(lengths.min()), length_max=int(lengths.max()))
    if data:
        fig, ax = plots.figure(7.2, 3.6)
        names = [n for n in ORDER if n in data and n != "pusht"]
        for i, n in enumerate(names):
            secs = np.array([e["length"] for e in data[n]["episodes"]]) / data[n]["info"]["fps"]
            jitter = np.random.default_rng(i).uniform(-0.18, 0.18, len(secs))
            color = plots.COLORS["data"] if n.startswith("real") else plots.COLORS["state"]
            ax.scatter(np.full(len(secs), i) + jitter, secs, s=9, alpha=0.7, color=color)
            ax.text(i, secs.max() + 0.4, f"{len(secs)}", ha="center", fontsize=8)
        top = max(e["length"] / data[n]["info"]["fps"] for n in names for e in data[n]["episodes"])
        ax.set_ylim(top=top + 1.3)
        ax.set_xticks(range(len(names)), names, fontsize=8)
        ax.set_ylabel("episode length (s)")
        ax.grid(alpha=0.3, axis="y")
        ax.set_title("Episode lengths of the course datasets (number of episodes on top; green: real arm)",
                     fontsize=9)
        plots.save(fig, out / "lesson13_lengths.png")

    # ---------------------------------------------------------------- Ex 2: the contract
    res["stats_max_rel_error"] = {}
    for n, d in data.items():
        written = json.loads((h.dataset_dir(n) / "meta" / "stats.json").read_text())
        got = mod.recompute_stats(d["data"], ["observation.state", "action"])
        errs = [abs(a - b) / max(abs(b), 1e-9) for key in got for stat in ("mean", "std", "min", "max")
                for a, b in zip(got[key][stat], written[key][stat])]
        res["stats_max_rel_error"][n] = float(f"{max(errs):.3g}")
    res["contract"] = {n: mod.validate(h.dataset_dir(n), h.SO101_CONTRACT) for n in present if n != "pusht"}
    res["download_megabytes"] = round(sum(f["bytes"] for n in present for f in json.loads(
        (h.dataset_dir(n) / "MANIFEST.json").read_text())["files"].values()) / 1e6, 2) if present else 0.0
    if "cosmos_70" in data:
        d = data["cosmos_70"]
        labels = d["data"].column("episode_index").to_numpy()
        short = [(e["episode_index"], int((labels == e["episode_index"]).sum()) - (e["to"] - e["from"]))
                 for e in d["episodes"] if e["to"] - e["from"] != int((labels == e["episode_index"]).sum())]
        res["index_ranges_cosmos_70"] = {"broken": len(short), "first_episode": short[0][0] if short else None,
                                         "rows_cut": sorted({s for _, s in short})}
    if res["contract"]:
        names = list(res["contract"])
        broken = [[any(p.startswith(rule + ":") for p in res["contract"][n]) for rule in RULES] for n in names]
        cells = [["breaks" if b else "keeps" for b in row] for row in broken]
        h.plot_diff_table([[n] + row for n, row in zip(names, cells)], ["dataset"] + RULES,
                          out / "lesson13_contract.png", "Each dataset against the contract of the simulated task",
                          [[False] + row for row in broken])

    # ---------------------------------------------------------------- Ex 3: the schema diff
    if "rack_left" in data:
        res["diff_to_rack_left"] = {n: {k: list(v) for k, v in mod.schema_diff(data["rack_left"], d).items()}
                                    for n, d in data.items() if n not in ("rack_left", "pusht")}
        if "real_50" in data:
            renamed = dict(data["real_50"], info=mod.rename_cameras(data["real_50"]["info"],
                                                                   {"wrist": "ego", "front": "external_D455"}))
            res["diff_real_50_after_rename"] = {k: list(v) for k, v in
                                                mod.schema_diff(data["rack_left"], renamed).items()}
    train = {"front": "ego", "wrist": "external_D455"}           # S2R 10: the modality file after its sed command
    evaluate = {"external_D455": "front", "ego": "wrist"}        # S2R 11: the rename map of lerobot_eval
    feeds = mod.camera_feeds(train, evaluate)
    res["camera_feeds"] = {k: list(v) for k, v in feeds.items()}
    rows = [[policy, t, e, "same" if t == e else "swapped"] for policy, (t, e) in feeds.items()]
    h.plot_diff_table(rows, ["policy input", "camera in training (S2R 10)", "camera in evaluation (S2R 11)",
                             "result"], out / "lesson13_cameras.png", "The camera behind each policy input",
                      [[False, False, False, t != e] for _, (t, e) in feeds.items()])

    # ---------------------------------------------------------------- Extension: trajectories
    res["trajectories"] = {}
    for n, d in data.items():
        groups = mod.distinct_trajectories(d)
        res["trajectories"][n] = {"episodes": len(d["episodes"]), "distinct": len(groups),
                                  "largest_group": max(len(v) for v in groups.values())}
    if {"rack_left", "cosmos_70", "augment_02"} <= set(data):
        base = set(mod.distinct_trajectories(data["rack_left"]))
        cos = mod.distinct_trajectories(data["cosmos_70"])
        extra = {k: v for k, v in cos.items() if k not in base}
        res["cosmos_extra"] = {"trajectories": len(extra), "copies": sorted(len(v) for v in extra.values()),
                               "frames_augment_02": data["augment_02"]["data"].num_rows -
                               data["rack_left"]["data"].num_rows,
                               "frames_cosmos_70": data["cosmos_70"]["data"].num_rows -
                               data["rack_left"]["data"].num_rows}
        fig, ax = plots.figure(6.4, 3.2)
        groups = sorted(extra.values(), key=lambda v: v[0])
        for g, members in enumerate(groups):
            ax.scatter(members, [g + 1] * len(members), s=22, color=plots.COLORS["data"])
        ax.set_yticks(range(1, len(groups) + 1))
        ax.set_xlabel("episode index in cosmos_70")
        ax.set_ylabel("trajectory (by action hash)")
        ax.grid(alpha=0.3)
        ax.set_title(f"The {sum(len(v) for v in groups)} Cosmos episodes hold {len(groups)} action trajectories",
                     fontsize=10)
        plots.save(fig, out / "lesson13_trajectories.png")

    sources = {
        "synthetic": "helpers.make_dataset (scripted pick-and-place, seed 7); tests test_ex1_*, test_ex2_each_mutation_breaks_its_own_rule",
        "missing_datasets": "datasets that check.py fetch --lesson 13 did not provide on this machine",
    }
    if data:
        sources.update({
            "datasets": "read_v3() and summary() of each downloaded dataset (fetch.py pins the commits)",
            "stats_max_rel_error": "recompute_stats() against meta/stats.json written by LeRobot; test test_ex2_recompute_stats_matches_lerobot",
            "contract": "validate() against helpers.SO101_CONTRACT; tests test_ex2_the_downloaded_datasets_against_the_sim_contract and test_ex2_the_private_datasets_against_the_sim_contract",
            "trajectories": "distinct_trajectories(): SHA-256 of the float32 actions of each episode; test test_ext_seventy_cosmos_episodes_hold_seven_trajectories",
        })
    if "diff_to_rack_left" in res:
        sources["diff_to_rack_left"] = "schema_diff(rack_left, X); test test_ex3_the_five_course_datasets"
    if "cosmos_extra" in res:
        sources["cosmos_extra"] = "trajectories of cosmos_70 that rack_left does not hold; frames = rows minus the 18,250 rows of rack_left"
    if "index_ranges_cosmos_70" in res:
        sources["index_ranges_cosmos_70"] = "rows of each cosmos_70 episode (column episode_index) against dataset_to_index - dataset_from_index"
    if present:
        sources["download_megabytes"] = "sum of the file sizes in MANIFEST.json of each downloaded dataset"
    sources["camera_feeds"] = "camera_feeds() with the maps of S2R 10 and S2R 11; test test_ex3_the_course_camera_maps_swap_the_inputs"
    versions = course.versions("pyarrow", "numpy")
    path = course.write_results(HERE, res, sources, target=target, quick=args.quick, versions=versions)
    print(f"wrote {path.relative_to(course.REPO)} and the figures in {out.relative_to(course.REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
