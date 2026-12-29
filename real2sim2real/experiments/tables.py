"""Write every table of measured numbers in docs/ from the files in results/. Nobody types such a number by hand.

    python3 real2sim2real/experiments/tables.py            # write the tables
    python3 real2sim2real/experiments/tables.py --check    # exit 1 when a table differs from its file

The way of a number: the run writes a log or a result file, a program collects it in results/NAME.json, and this file makes the table.
A table stands between <!-- table:NAME --> and <!-- end:NAME -->. The function with that name makes it.
"""
import json
import math
import pathlib
import re
import statistics
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def load(name: str) -> dict:
    return json.loads((ROOT / "results" / f"{name}.json").read_text())


def trials(d: dict) -> str:
    """186 of 200 (88.6 to 95.8 %)"""
    return f"{d['successes']} of {d['episodes']} ({wilson(d['successes'], d['episodes'])})"


def wilson(k: int, n: int, z: float = 1.96) -> str:
    """95 % interval for the true share when k of n trials succeed."""
    p, w = k / n, z * z / n
    middle, half = (p + w / 2) / (1 + w), z * math.sqrt(p * (1 - p) / n + w / (4 * n)) / (1 + w)
    return f"{100 * abs(middle - half):.1f} to {100 * (middle + half):.1f} %"


# -- docs/comparisons.md ------------------------------------------------------------------------------
def splat_race():
    rows = []
    for r in load("splat_race")["rows"]:
        each = r["psnr_of_each_photo"]
        rows.append([r["name"], r["needs"], f"**{r['psnr']:.1f} dB**", f"{min(each):.1f} dB", f"{max(each):.1f} dB"])
    return ["Method", "Needs", "PSNR, mean of 14 photos", "Worst photo", "Best photo"], rows


def tokengs_start():
    runs = {(r["start"], r["steps"]): r for r in load("tokengs_start")["rows"]}
    rows = []
    for steps in (250, 1000, 3000, 7000):
        a, b = runs["depth", steps], runs["tokengs5", steps]
        rows.append([f"{steps:,}", f"{a['psnr']:.1f} dB", f"{b['psnr']:.1f} dB", *(f"{100 * r['depth_error_mean']:.0f} %" for r in (a, b)),
                     *(f"{r['seconds_with_network']:.0f} s" for r in (a, b))])
    return ["Steps of the fit", "PSNR, start from depth maps", "PSNR, start from TokenGS", "Depth error, depth maps", "Depth error, TokenGS",
            "Time, depth maps", "Time, TokenGS"], rows


def rays():
    rows = []
    for r in load("rays")["rows"]:
        each = r["psnr_of_each_photo"]
        rows.append([r["how"], f"**{r['PSNR on hidden photos']} dB**", f"{min(each):.1f} dB", f"{max(each):.1f} dB", r["one picture"], r["training"]])
    return ["RTX A6000, 10,000 steps", "PSNR, mean of 14 photos", "Worst photo", "Best photo", "Time for one picture", "Training"], rows


def newton_table():
    rows = [[r["solver"], *(f"{t['moved_mm']:.3g} mm" for t in r["things"])] for r in load("newton_table")["rows"]]
    return ["Solver of Newton", "Orange cutter moved", "Banana moved", "Purple bottle moved"], rows


def renderers():
    speed = {(r["renderer"], r["worlds"], r["pixels"]): r["pictures per second"] for r in load("renderers")["rows"]}
    sizes = dict.fromkeys((worlds, pixels) for _, worlds, pixels in speed)
    return ["Worlds, pixels", "Newton Warp", "OVRTX, full materials"], [
        [f"{w:,}, {p}", *(f"{speed[name, w, p]:,}" for name in ("Newton Warp", "OVRTX, full materials"))] for w, p in sizes]


def contact_shapes():
    return ["Shapes that touch", "Steps per second", "GB for 65,536 worlds", "Tins lifted in its own world, each seed", "Tins lifted in the detailed world"], [
        [r["contact shapes"], f"{r['steps per second'] / 1e6:.2f} million", f"{r['GB for 65,536 worlds']:.0f}",
         r["tins lifted where it trained, each seed"], r["tins lifted in the detailed world"]] for r in load("contact_shapes")["rows"]]


def policy_speed():
    return ["GPU", "One answer, median of 100", "GPU without work"], [
        [r["gpu"], f"{r['p50_ms']:.0f} ms", f"{100 * r['nsight']['waiting']:.0f} %" if r.get("nsight") else "not measured"] for r in load("policy_speed")["rows"]]


def rl_bench():
    d = load("rl_bench")
    rows = [[r["learner"], r["robots that can do it at the end"], r["tins lifted"], r["with slippery fingers"]] for r in d["rows"]]
    return ["Learner", "Seeds that lift at the end", "Tins lifted", "Slippery fingers"], [*rows, ["Script, no learning", "", *d["scripted_pick"].values()]]


def student_sight():
    return ["Camera", "Teacher runs", "Bottles at the goal", "Each seed, of 100", "95 % range"], [
        [r["camera"], f"{r['teacher runs']:,}", f"{r['successes']} of {r['episodes']}", ", ".join(map(str, r["each seed"])),
         wilson(r["successes"], r["episodes"])] for r in load("student_sight")["rows"]]


def artifixer():
    scenes, rows = [load("r2s_summary")["artifixer"][s]["methods"] for s in ("eyeful_kitchen", "mip360_counter")], []
    for key in scenes[0]:
        name, size = key.rsplit("_", 1)
        row = [{"artifixer": "ArtiFixer", "artifixer3d": "ArtiFixer3D", "artifixer3d_plus": "ArtiFixer3D+"}[name], size.replace("p", ".").upper()]
        for m in (s[key] for s in scenes):
            row += ["{:+.2f} [{:+.2f}, {:+.2f}]".format(m["psnr_minus_base"], *m["psnr_minus_base_ci95"]), f"{m['lpips_minus_base']:+.3f}"]
        rows.append(row)
    return ["Method", "Model", "Kitchen PSNR, dB", "Kitchen LPIPS", "Counter PSNR, dB", "Counter LPIPS"], rows


# -- docs/viewer_and_isaac_sim.md ---------------------------------------------------------------------
def viewer():
    kitchen, garden = load("view_splat_kitchen"), load("live_3dgrut_garden")
    live = garden["run1_with_browser"]
    return ["Program", "Scene", "Gaussians", "Time for one picture, median", "GPU"], [
        ["`view_splat.py`", "kitchen, 779 x 520 pixels", f"{kitchen['gaussians']:,}", f"{kitchen['ms_median']:.1f} ms", kitchen["gpu"]],
        ["`train_3dgrut_live.py`", "garden, during the training", f"{live['gaussians_at_last_live_frame']:,}", f"{live['frame_ms_median']:.1f} ms", garden["gpu"]]]


def isaac_sim():
    """PSNR of the picture from Isaac Sim against the picture from gsplat, for the three hidden cameras."""
    export, rows = load("isaac_usd_export_kitchen")["splat_files"], []
    checks = [load(f"isaac_usd_kitchen{gpu}") for gpu in ("", "_a100")]
    for key, name in (("nurec", "NuRec volume"), ("particle_field", "ParticleField")):
        row = [name, f"`{export[key]['file']}`", f"{export[key]['bytes'] / 1e6:.0f} MB"]
        for d in checks:
            each = [c[f"psnr_{key}_vs_gsplat"] for c in d["cameras"]]
            row += [f"**{d['summary'][f'psnr_{key}_vs_gsplat_mean']:.1f} dB** ({', '.join('no picture' if x is None else f'{x:.1f}' for x in each)})"]
        rows.append(row)
    return ["Format of the splat", "File", "Size", *(f"{d['gpu']}: mean (each camera)" for d in checks)], rows


# -- docs/robots.md -----------------------------------------------------------------------------------
def pi05():
    names = {"tidybot_main": "TidyBot, table: pick and place", "g1_main": "G1, table: pick and place",
             "tidybot_mip360hold": "TidyBot, counter: remove and hold", "g1_mip360hold": "G1, counter: remove and hold"}
    runs, rows = load("r2s_summary")["pi05"], []
    for key, name in names.items():
        r = runs[key]
        rows.append([name, ", ".join(str(s["successes"]) for s in r["seeds"].values()), "{} of {}".format(*r["pooled"]), wilson(*r["pooled"]),
                     "{} of {}".format(*r["droid_zero_shot"])])
    return ["Robot, scene, task", "Each seed, of 100", "All seeds", "95 % range", "Without training"], rows


def preview():
    columns = {"video/nominal": "Scene from video", "video/perturbed": "Scene from video, with errors", "truth/nominal": "True scene", "truth/perturbed": "True scene, with errors"}
    names = {"default": "Default plan (`demos.openarm_pick`)", "first": "First approach of the longer list", "preview_mmp": "Preview in Metamorphysics"}
    data = load("openarm_preview_benchmark")["table"]
    return ["Planner, 100 new layouts", *columns.values()], [[name, *(f"{100 * data[c]['planners'][key]['success_rate']:.1f} %" for c in columns)] for key, name in names.items()]


def hold():
    rows = []
    for robot, name in (("tidybot", "TidyBot"), ("g1", "G1")):
        d = load(f"mipnerf360_counter_{robot}")
        low = d["friction_ablation"]["0.02"]
        rows.append([name, trials(d["recorded_seeds"]), trials(d["heldout_seeds"]), f"{low['successes']} of {low['episodes']}"])
    return ["Robot", "Script, seeds for the training data", "Script, new seeds", "With friction 0.02"], rows


def walking():
    push, force = (load(f"g1_loco_{name}")["conditions"] for name in ("push", "push_force"))
    rows = []
    for r in load("g1_loco")["runs"]:
        seed, walk = r["run"], r["eval"]["conditions"]["no_payload"]
        rows.append([seed.removeprefix("seed"), f"{walk['falls']} of {walk['episodes']}", f"{walk['segment_err_xy_l2_mean']:.3f} m/s", f"{100 * push['walking']['survived'][seed]:.0f} %",
                     *(f"{force[way]['strongest_force_before_a_fall_N'][seed]} N" for way in ("walking", "standing"))])
    return ["Seed", "Falls in walks of 20 s", "Error of the walking speed", "Pushes survived", "Strongest push, walking", "Strongest push, standing"], rows


# -- docs/your_own_photos.md --------------------------------------------------------------------------
def photo_sets():
    names = {"counter": "Real counter, all around", "side": "Rendered table, one side", "walk": "Rendered table, walk of 220°"}
    runs = {(r["kind"], r["photos"], r["poses"]): r for r in load("photos_to_pick")["table"]}
    rows = []
    for kind, name in names.items():
        for photos in (5, 9, 17):
            row = [name, str(photos)]
            for r in (runs[kind, photos, f"poses.{tool}"] for tool in ("colmap", "vggt")):
                right = r.get("path_right", r["all_cameras"])        # only the rendered table has a true path to compare with
                row += [f"{right} of {r['sets']}", f"{r['scene_settles']} of {r['sets']}", ", ".join(map(str, r["picks_of_10"])) if r["scene_settles"] else "none"]
            rows.append(row)
    return ["Photo set", "Photos", "COLMAP: cameras", "settles", "picks", "VGGT: cameras", "settles", "picks"], rows


def photo_errors():
    """The one-sided photo sets of the rendered table whose camera path is right, so within 5 cm of the truth."""
    cases = [c for c in load("photos_to_pick")["cases"] if c["kind"] == "side" and c["camera_check"]["camera_rmse_mm"] < 50]
    size = [c["camera_check"]["size_error"] for c in cases]
    alone = [(1 + s) / c["stages"]["metric.mono_depth"]["ruler_correction"] - 1 for s, c in zip(size, cases)]
    values = {"Up direction": ("{:.1f}°", 1, [c["camera_check"]["tilt_deg"] for c in cases]),
              **{name: ("{:.1f} cm", 100, [c["errors_m"][key] for c in cases]) for name, key in
                 (("Distance between two objects", "object_distances"), ("Size of the tin", "tin_size"), ("Table height over the floor", "table_height"))},
              "Size of the camera path, with one measured length": ("{:.1f} %", 100, size),
              "Size of the camera path, from the network alone": ("{:.1f} %", 100, alone)}
    rows = []
    for name, (form, factor, errors) in values.items():
        errors = [factor * abs(e) for e in errors]
        rows.append([name, form.format(statistics.median(errors)), form.format(max(errors))])
    return [f"Quantity, {len(cases)} photo sets", "Median error", "Largest error"], rows


# -- docs/hub.md --------------------------------------------------------------------------------------
def browser():
    return ["Finger friction of the TidyBot", "Tin on the goal", "95 % range"], [
        [f"{r['finger_friction']}", f"{r['successes']} of {r['episodes']}", wilson(r["successes"], r["episodes"])] for r in load("space_tidybot")["table"]]


# -- docs/results.md ----------------------------------------------------------------------------------
def questions():
    """One row for each question: the answer in one sentence, and the file or page behind it."""
    def file(name):
        return f"[`{name}.json`](../results/{name}.json)"

    r = {name: load(name) for name in ("recon_synthetic", "public_scan_kitchen", "g1_expert_tabletop_r2s", "tidybot_expert_synthetic", "tidybot_grip_bench", "isaac_usd_kitchen",
                                       "live_3dgrut_garden", "openarm_preview_benchmark", "recovery_openarm_truth", "openarm_rl_lift")}
    depth = [r["recon_synthetic"]["by_depth_weight"][w] for w in ("0", "0.1")]
    scan = {k: v["result"] for k, v in r["public_scan_kitchen"]["stages"].items()}
    sets = {(x["photos"], x["poses"]): x for x in load("photos_to_pick")["table"] if x["kind"] == "counter"}
    g1 = next(x for x in load("g1_loco")["runs"] if x["run"] == "seed3")["eval"]["conditions"]
    slip = r["g1_expert_tabletop_r2s"]["friction_ablation"]
    pads = [x["held_total_N"] for x in r["tidybot_grip_bench"]["rows"]]
    isaac, garden = r["isaac_usd_kitchen"], r["live_3dgrut_garden"]
    candle = {robot: load(f"mipnerf360_counter_{robot}")["heldout_seeds"] for robot in ("tidybot", "g1")}
    pi = {k: dict(zip(("successes", "episodes"), v["pooled"])) for k, v in load("r2s_summary")["pi05"].items()}
    fixer = {k: [m["psnr_minus_base"] for name, m in v["methods"].items() if name in ("artifixer3d_14b", "artifixer3d_1p3b")] for k, v in load("r2s_summary")["artifixer"].items()}
    soft = json.loads((ROOT / "softbody_eval" / "results" / "softbody_eval.json").read_text())["tasks"]
    plan = r["openarm_preview_benchmark"]["table"]["video/nominal"]["planners"]
    again = r["recovery_openarm_truth"]["summary"]["recovered"]
    slippery = {x["who"]: f"{x['successes']} of {x['episodes']}" for x in r["openarm_rl_lift"]["table"] if x["finger_friction"] == 0.1}
    rows = [
        ["Does dense depth help the splat?", f"Yes. The depth error falls from {100 * depth[0]['depth_absrel_mean']['mean']:.1f} to {100 * depth[1]['depth_absrel_mean']['mean']:.1f} % "
         f"of the distance. PSNR falls a little, from {depth[0]['psnr_mean']['mean']:.1f} to {depth[1]['psnr_mean']['mean']:.1f} dB", file("recon_synthetic")],
        ["Does a public photo scan work without phone sensors?", f"Yes. COLMAP places {scan['poses.colmap']['registered']} of {scan['poses.colmap']['frames']} photos, and the scene stays still: "
         f"{1e6 * scan['export.mujoco_urdf']['max_shift_m']:.0f} µm in 5 s", file("public_scan_kitchen")],
        ["How many photos does a scene need?", f"Of a real counter, 17. They give a stable scene in {sets[17, 'poses.vggt']['scene_settles']} of 3 tries, and 9 photos in {sets[9, 'poses.vggt']['scene_settles']} of 3",
         "[Your own photos](your_own_photos.md#how-many-photos-does-a-scene-need)"],
        ["Can the G1 walk while its arms move?", f"Yes. {g1['no_payload']['falls']} falls in {g1['no_payload']['episodes']} walks of 20 s, and {g1['payload_0.3kg_one_hand']['falls']} with 0.3 kg in one hand", file("g1_loco")],
        ["Can the G1 walk, grasp, carry and place?", f"The script succeeds in {trials(r['g1_expert_tabletop_r2s']['heldout_seeds'])} new layouts", file("g1_expert_tabletop_r2s")],
        ["Does friction alone hold the tin?", f"Yes. With hand friction 0.02 the G1 lifts it in {slip['0.02']['successes']} of 20 tries, with 0.05 in {slip['0.05']['successes']} of 20", file("g1_expert_tabletop_r2s")],
        ["How firmly does TidyBot hold it?", f"Its pads hold {min(pads):.0f} to {max(pads):.0f} N before the tin slips. The tin weighs {r['tidybot_grip_bench']['rows'][0]['weight_N']:.1f} N", file("tidybot_grip_bench")],
        ["Can TidyBot pick and place by a script?", f"Yes, in {trials(r['tidybot_expert_synthetic']['heldout_seeds_1000_1199'])} new layouts", file("tidybot_expert_synthetic")],
        ["Does the scene load in Isaac Sim 6.2?", f"Yes. The NuRec picture reaches {isaac['summary']['psnr_nurec_vs_gsplat_mean']:.1f} dB against gsplat", "[Viewer and Isaac Sim](viewer_and_isaac_sim.md#does-isaac-sim-show-the-same-picture)"],
        ["Can I watch a splat learn?", f"Yes, in the browser. One picture takes {garden['run1_with_browser']['frame_ms_median']:.0f} ms during the training", "[Viewer and Isaac Sim](viewer_and_isaac_sim.md#watch-a-splat-learn)"],
        ["Can a robot take a candle off a scanned counter and hold it?", f"By a script: TidyBot in {trials(candle['tidybot'])}, the G1 in {trials(candle['g1'])}", "[Remove and hold](robots.md#remove-and-hold-on-a-scanned-counter-mip-nerf-360)"],
        ["Can pi0.5 learn pick and place from the script?", f"In part: TidyBot {trials(pi['tidybot_main'])}, G1 {trials(pi['g1_main'])}. Without training: 0 of 100", "[pi0.5 LoRA policies](robots.md#pi05-lora-policies)"],
        ["Can pi0.5 learn to take the candle?", f"The G1 in {trials(pi['g1_mip360hold'])}. TidyBot hardly: {trials(pi['tidybot_mip360hold'])}", "[pi0.5 LoRA policies](robots.md#pi05-lora-policies)"],
        ["Does a video network repair a scan with few photos?", "ArtiFixer3D does: " + " and ".join(f"{min(v):+.1f} to {max(v):+.1f} dB on the {k.split('_')[1]}" for k, v in fixer.items()),
         "[ArtiFixer](comparisons.md#artifixer-when-a-generative-fixer-helps)"],
        ["Does a soft-body simulator rank policies like the real robot?", ". ".join("{}: correlation {:.2f} (95 % range {:.2f} to {:.2f}) over {} policies".format(
            name, (a := soft[key]["agreement"]["ours_vs_paper_real"])["pearson"], *a["pearson_bootstrap95"], len(soft[key]["checkpoints"]))
         for key, name in (("rope", "Rope"), ("pusht", "T-block"))), "[Soft bodies](../softbody_eval/README.md)"],
        ["Does a preview in a second simulator find better grasps?", f"Yes. {100 * plan['preview_mmp']['success_rate']:.0f} % of the picks succeed, and {100 * plan['default']['success_rate']:.0f} % without it",
         "[Preview before the motion](robots.md#preview-before-the-motion)"],
        ["What should the robot do after a failed pick?", f"Look again and plan anew. The same motion saves {again['repeat@0']['successes']} of {again['repeat@0']['episodes']} failed picks, a recovery skill {again['skill@0']['successes']}",
         "[Recovery](../recovery/README.md)"],
        ["Does practice help with slippery fingers?", f"Yes. At friction 0.1 the script lifts the tin in {slippery['script']} tries. Four trained policies lift it in {slippery['all policies']}",
         "[Reinforcement learning](../rl/README.md)"]]
    return ["Question", "Answer", "Numbers"], rows


def gpu_values() -> tuple[list, dict]:
    rows = load("gpu_profile")["rows"]
    return list(dict.fromkeys(r["gpu"] for r in rows)), {(r["gpu"], r["workload"], r["metric"], r.get("kernel", "")): r["mean"] for r in rows}


def gpu_time():
    gpus, value = gpu_values()
    back = "rasterize_to_pixels_3dgs_bwd_kernel"
    columns = (("splat", "fit_seconds", "", "{:.1f} s"), ("splat", "psnr_db", "", "{:.2f} dB"), ("splat", "gpu_busy_percent", "", "{:.0f} %"), ("splat", "top_kernel_percent", back, "{:.0f} %"),
               ("policy", "answer_ms_p50", "", "{:.1f} ms"), ("policy", "answer_ms_p95", "", "{:.1f} ms"), ("policy", "gpu_busy_percent", "", "{:.0f} %"))
    return ["GPU", "Train the Gaussians", "PSNR", "GPU busy", "Largest kernel", "One answer, median", "95th percentile", "GPU busy"], [
        [g.removeprefix("NVIDIA "), *(form.format(value[(g, *key)]) for *key, form in columns)] for g in gpus]


def gpu_kernels():
    gpus, value = gpu_values()
    columns = [(f"rasterize_to_pixels_3dgs_{k}_kernel", m, form) for k in ("bwd", "fwd") for m, form in (("compute", "{:.0f} %"), ("memory", "{:.1f} %"))]
    return ["GPU", "Backward kernel: compute", "Backward kernel: memory", "Forward kernel: compute", "Forward kernel: memory"], [
        [g.removeprefix("NVIDIA "), *(form.format(value[g, "splat", f"{m}_percent_of_peak", k]) for k, m, form in columns)] for g in gpus]


def table_things():
    """docs/objects.md: the four objects of the test room, as the scan sees them."""
    size = lambda v: " x ".join(map(str, v))
    return (["Real object", "Name from the network", "Real size in mm", "Size in the scan in mm", "Place is off by", "Real mass", "Guessed mass"],
            [[r["object"].replace("_", " "), r["found_as"], size(r["true_size_mm"]), size(r["found_size_mm"]), f"{r['place_off_mm']} mm", f"{r['true_kg']} kg", f"{r['guessed_kg']:.2f} kg"]
             for r in load("table_things")["rows"]])


PAGES = {"objects": (table_things,),
         "comparisons": (splat_race, tokengs_start, rays, newton_table, renderers, contact_shapes, policy_speed, rl_bench, student_sight, artifixer),
         "viewer_and_isaac_sim": (viewer, isaac_sim),
         "robots": (pi05, preview, walking, hold),
         "your_own_photos": (photo_sets, photo_errors),
         "hub": (browser,),
         "results": (questions, gpu_time, gpu_kernels)}

def write(page: str, tables: tuple, check: bool) -> bool:
    """True when the page was not current."""
    file = ROOT / "docs" / f"{page}.md"
    old = text = file.read_text()
    for make in tables:
        head, rows = make()
        table = "\n".join("| " + " | ".join(row) + " |" for row in (head, ["---"] * len(head), *rows))
        text, n = re.subn(rf"(<!-- table:{make.__name__} -->\n).*?(<!-- end:{make.__name__} -->)", lambda m: f"{m[1]}{table}\n{m[2]}", text, flags=re.S)
        assert n == 1, f"{file.name} needs one place for the table {make.__name__}"
    if not check:
        file.write_text(text)
    return text != old


def main() -> None:
    check = "--check" in sys.argv
    changed = [page for page, tables in PAGES.items() if write(page, tables, check)]
    if check and changed:
        sys.exit(f"not current: {', '.join(changed)}. Run tables.py")


if __name__ == "__main__":
    main()
