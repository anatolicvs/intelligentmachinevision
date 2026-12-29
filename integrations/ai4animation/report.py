"""The measured tables of README.md, made from the results files. No number is typed by hand.

    python -m integrations.ai4animation.report              # prints each table
    python -m integrations.ai4animation.report --write      # replaces the tables in README.md

README.md holds each table between the two comment lines "<!-- report:NAME -->" and "<!-- /report:NAME -->".
tests/test_ai4animation.py checks that the text between them is what this script prints.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results"


def load(name):
    path = RES / name
    return json.loads(path.read_text()) if path.is_file() else {}


def table(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(r) + " |" for r in rows])


def data(r, u):
    e = r["e1"]
    rows = [["Robot", f"{e['robot']}, {e['joints']} joints, {e['robot_mass_kg']:.2f} kg"],
            ["Our forward kinematics against MuJoCo, largest difference", f"{e['fk_against_mujoco_m']:.1e} m"],
            ["Inverse then forward kinematics, largest difference", f"{e['ik_round_trip_m']:.1e} m"],
            ["Clips", f"{e['clips']}, of which {e['clips_from_stand']} start from standing"],
            ["Motion data", f"{e['frames']} frames at {e['fps']} frames per second = {e['seconds']:.0f} s, {e['megabytes_as_float32']:.2f} MB"],
            ["Training pairs (pose and command, next 0.5 s)", f"{e['training_pairs']}"]]
    return table(["Item", "Value"], rows)


def script(r, u):
    rows = [[f"{s['command_mps']:.1f}", f"{s['stride_frequency_hz']:.2f}", f"{s['step_frequency_hz']:.2f}", f"{s['lift_m']:.3f}",
             f"{s['implied_speed_mps']:.2f}", f"{s['playback_foot_skate_mps']:.3f}"] for s in r["e1"]["scripted_trot"]]
    return table(["Command (m/s)", "Stride frequency of the script (Hz)", "Counted steps of one foot (1/s)", "Foot lift (m)",
                  "Speed that the stance feet imply (m/s)", "Foot sliding in playback (m/s)"], rows)


def phase_fft(r, u):
    rows = [[f"{s['command_mps']:.1f}", f"{s['true_frequency_hz']:.2f}", f"{s['fft_frequency_hz']:.2f}", f"{s['fft_frequency_spread_hz']:.2f}",
             f"{s['phase_error_cycles']:.3f}", f"{s['rebuild_error_over_variance']:.2f}"] for s in r["e2"]["fft_on_one_joint"]]
    return table(["Command (m/s)", "Stride frequency (Hz)", "F of equation 3 (Hz)", "Spread of F over the clip (Hz)",
                  "Phase error (cycles)", "Error of the rebuilt sinusoid / variance"], rows)


def pure_sinusoid(r, u):
    rows = [[f"{s['cycles_in_window']:.1f}", f"{s['true_frequency_hz']:.2f}", f"{s['fft_frequency_hz']:.2f}", f"{s['fft_amplitude']:.2f}"]
            for s in r["e2"]["pure_sinusoid"]]
    return table(["Cycles in the window", "True frequency (Hz)", "F of equation 3 (Hz)", "A of equation 3 (true: 1)"], rows)


def phase_pae(r, u):
    rows = []
    for label in ("fft layer, 2 channels", "fft layer, 1 channel", "learned heads, 2 channels"):
        s = r["e2"][label]
        harmonics = "; ".join(", ".join(str(c["harmonic"]) for c in run["channels"]) for run in s["runs"])
        rows.append([f"Ours: {label}", harmonics, f"{s['best_frequency_error_hz']:.2f}",
                     f"{s['best_phase_error_cycles']:.3f}", f"{s['best_clock_error_cycles']:.3f}", f"{s['error_over_variance']:.3f}"])
    pae = u.get("pae", {})
    if "channels" in pae:
        best = min(pae["channels"], key=lambda c: c["frequency_error_hz"] + c["phase_error_cycles"])
        rows.append(["Upstream model class, 2 channels, same data, 1 run", ", ".join(str(c["harmonic"]) for c in pae["channels"]), f"{best['frequency_error_hz']:.2f}",
                     f"{best['phase_error_cycles']:.3f}", "not measured", f"{pae['error_over_variance']:.3f}"])
    return table(["Model", "Harmonic of each channel (runs apart by ;)", "Frequency error, best channel (Hz)", "Phase error (cycles)",
                  "Clock error after 0.1 s (cycles)", "Rebuild error / variance"], rows)


def two_answers(r, u):
    labels = {"plain": "Ours: plain network, mean squared error"}
    for shape in ("8 x 8", "1 x 64", "32 x 2"):
        labels[f"codebook {shape}"] = f"Ours: codebook matching, {shape}, one-hot codes"
        labels[f"codebook {shape}, soft codes in training"] = f"Ours: codebook matching, {shape}, soft codes in training"
    rows = [[label, "3", f"{r['e3']['toy'][key]['error_to_nearest_answer']:.2f} (worst {r['e3']['toy'][key]['error_worst']:.2f})",
             f"{r['e3']['toy'][key]['size_ratio']:.2f}", f"{100 * r['e3']['toy'][key]['share_plus']:.0f} %"] for key, label in labels.items()]
    for key, t in u.get("toy", {}).items():
        if isinstance(t, dict) and "error_to_nearest_answer" in t:
            rows.append([f"Upstream class: {key}", "1", f"{t['error_to_nearest_answer']:.2f}", f"{t['size_ratio']:.2f}", f"{100 * t['share_plus']:.0f} %"])
    return table(["Model (code book: channels x classes)", "Runs", "Distance to the nearer answer / size of the answer",
                  "Size of the output / size of the answer", "Outputs nearer to +"], rows)


def first_step(r, u):
    g = r["e3"]["first_step"]
    rows = [["Data, " + str(g["data"]["starts"]) + " starts", f"{g['data']['one_sidedness']:.2f}", f"{g['data']['lift_first_pair_m']:.3f}", "0.000",
             f"{100 * g['data']['share_pair_a_first']:.0f} %"],
            ["Plain network", f"{g['plain']['one_sidedness']:.2f}", f"{max(g['plain']['lift_pair_a_m'], g['plain']['lift_pair_b_m']):.3f}",
             f"{min(g['plain']['lift_pair_a_m'], g['plain']['lift_pair_b_m']):.3f}", "one output only"],
            ["Codebook matching, 64 samples for each command", f"{g['codebook']['one_sidedness']:.2f}", f"{g['codebook']['lift_first_pair_m']:.3f}",
             f"{g['codebook']['lift_other_pair_m']:.3f}", f"{100 * g['codebook']['share_pair_a_first']:.0f} %"]]
    return table(["Source of the first 0.17 s after the command", "One-sidedness (1 = one pair only)", "Lift of the pair that lifts more (m)",
                  "Lift of the other pair (m)", "Pair FR + RL first"], rows)


def own_output(r, u):
    rows = []
    for row in r["e4"]["rows"]:
        d = row["data"]
        rows.append([f"{row['command_mps']:.1f}", "data", "1.00", f"{d['step_frequency_hz']:.2f}", f"{d['implied_speed_mps']:.2f}", "0.00"])
        for kind, label in (("plain", "plain network"), ("codebook", "codebook matching")):
            s = row[kind]
            rows.append(["", label, f"{s['lift_ratio_last_5s']:.2f} (worst run {s['lift_ratio_worst']:.2f})", f"{s['step_frequency_last_5s_hz']:.2f}",
                         f"{s['implied_speed_last_5s_mps']:.2f}", f"{s['pose_gap_to_data_rad']:.2f}"])
    return table(["Command (m/s)", "Source", "Foot lift / foot lift of the data", "Steps of one foot (1/s)",
                  "Speed that the stance feet imply (m/s)", "Distance to the nearest data pose (rad)"], rows)


def robot_references(r, u):
    rows = []
    for row in r["e5"]["references"]:
        vx, _, wz = row["command"]
        for i, name in enumerate(("scripted", "codebook", "plain")):
            a, m = row[name]["animation"], row[name]["robot"]
            turn = "" if m["yaw_ratio"] is None else f", turn {m['yaw_ratio']:.2f}"
            rows.append([f"{vx:.1f} m/s, {wz:.1f} rad/s" if i == 0 else "", name, f"{a['foot_skate_mps']:.2f}", f"{m['speed_ratio']:.2f}{turn}",
                         f"{m['foot_skate_mps']:.2f}", f"{m['tilt_max_deg']:.0f}", f"{m['tracking_rms_rad']:.3f}",
                         f"{100 * m['torque_at_limit_share']:.1f} %", "yes" if m["fell"] else "no"])
    return table(["Command", "Reference", "Animation: foot sliding (m/s)", "Robot: speed / command", "Robot: foot sliding (m/s)",
                  "Robot: largest tilt (deg)", "Robot: joint error, RMS (rad)", "Robot: torque at the limit", "Robot fell"], rows)


def robot_worlds(r, u):
    rows = [[w["world"], f"{w['speed_ratio']:.2f}", f"{w['foot_skate_mps']:.2f}", f"{w['tilt_max_deg']:.0f}", f"{w['tracking_rms_rad']:.3f}",
             f"{100 * w['torque_at_limit_share']:.1f} %", f"at {w['fell_at_s']:.1f} s" if w["fell"] else "no"] for w in r["e5"]["worlds"]]
    return table(["World", "Speed / command", "Foot sliding (m/s)", "Largest tilt (deg)", "Joint error, RMS (rad)", "Torque at the limit", "Fell"], rows)


def first_step_robot(r, u):
    f = r["e5"]["first_step_on_robot"]
    rows = [[name.capitalize(), str(v["runs"]), f"{v['both_pairs_up_m']:.3f} (worst {v['both_pairs_up_worst_m']:.3f})", f"{v['deepest_push_m']:.3f}",
             "one output only" if v["runs"] == 1 else f"{100 * v['share_pair_a_first']:.0f} %", f"{v['trunk_drop_m']:.3f}"] for name, v in f.items()]
    return table(["Generator", "Runs", "Both pairs lifted at the same time (m)", "Deepest push of a foot below standing (m)",
                  "Pair FR + RL first", "Robot: trunk drop in the first 0.5 s (m)"], rows)


def upstream_motions(r, u):
    rows = [[name, str(m["files"]), str(m["joints"]), f"{m['framerate']:.0f}", f"{m['seconds']:.0f}", f"{m['megabytes']:.1f}"]
            for name, m in u.get("motions", {}).items()]
    return table(["Folder under Demos/_ASSETS_", "Motion files", "Joints", "Frames per second", "Seconds", "MB"], rows)


def upstream_networks(r, u):
    rows = []
    for name, n in u.get("networks", {}).items():
        if "error" in u["networks"]:
            break
        book = f"{n['codebook_channels']} x {n['codebook_classes']}" if "codebook_channels" in n else "none"
        rows.append([f"`{name}`", n["class"].split("Models.")[-1], f"{n['parameters'] / 1e6:.2f} M", str(n["input_dim"]),
                     " x ".join(str(v) for v in n["output_shape"][1:]), book, str(max(n["layer_widths"])), f"{n['forward_ms_cpu']:.1f}"])
    return table(["File under Demos/", "Class", "Parameters", "Inputs", "Outputs", "Code book (channels x classes)", "Widest layer",
                  "One forward pass, CPU (ms)"], rows)


def upstream_controller(r, u):
    c = u.get("controller", {})
    if "error" in c or not c:
        return table(["Item", "Value"], [["Result", c.get("error", "not run")]])
    rows = [["Default character `dog`", c.get("start_error_dog", "started")],
            ["Network file name", c.get("file_name", "as the program asks")],
            ["Device", c.get("device", "CUDA")],
            ["Character that ran", c["character"]],
            ["Simulated time", f"{c['seconds']:.0f} s in {c['frames']} frames"],
            ["Speed of the update loop, CPU", f"{c['frames_per_wall_second']:.0f} frames per second"],
            ["Target speed of the program", f"{c['target_speed_mps']:.2f} m/s"],
            ["Root speed, second half", f"{c['root_speed_mps']:.2f} m/s"],
            ["Distance of the root", f"{c['distance_m']:.2f} m"]]
    return table(["Item", "Value"], rows)


TABLES = {f.__name__: f for f in (data, script, phase_fft, pure_sinusoid, phase_pae, two_answers, first_step, own_output, robot_references, robot_worlds,
                                  first_step_robot, upstream_motions, upstream_networks, upstream_controller)}


def render():
    r, u = load("results.json"), load("upstream_check.json")
    return {name: make(r, u) for name, make in TABLES.items()}


def in_readme(text):
    return {m.group(1): m.group(2).rstrip("\n") for m in re.finditer(r"<!-- report:(\w+) -->\n(.*?)<!-- /report:\1 -->", text, re.S)}


def write(readme=HERE / "README.md"):
    text = readme.read_text()
    for name, body in render().items():
        pattern = re.compile(rf"<!-- report:{name} -->\n.*?<!-- /report:{name} -->", re.S)
        if not pattern.search(text):
            raise SystemExit(f"README.md has no place for the table {name}")
        text = pattern.sub(lambda _: f"<!-- report:{name} -->\n{body}\n<!-- /report:{name} -->", text)
    readme.write_text(text)


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if "--write" in args:
        write()
        print(f"[report] wrote {len(TABLES)} tables into README.md")
        return
    for name, body in render().items():
        print(f"\n## {name}\n{body}")


if __name__ == "__main__":
    main()
