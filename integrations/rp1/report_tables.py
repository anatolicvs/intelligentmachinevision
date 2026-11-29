"""Print the result files of the RP1 integration as Markdown tables (ours).

The tables of integrations/rp1/README.md and third_party/_digests/rp1.md come from this script.

Usage (from the repository root):
  pixi run --frozen -e pora python integrations/rp1/report_tables.py            # all tables
  pixi run --frozen -e pora python integrations/rp1/report_tables.py joints     # one table

Needs: the JSON files in integrations/rp1/results. Standard library only.
"""

from __future__ import annotations

import json
import pathlib
import sys

RESULTS = pathlib.Path(__file__).resolve().parent / "results"


def load(name: str) -> dict | None:
    path = RESULTS / name
    return json.loads(path.read_text()) if path.is_file() else None


def table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def variants(audit: dict) -> str:
    rows = []
    for m in audit["models"]:
        s, st, stiff, sp = m["summary"], m["stand_test"], m["stand_test_stiff"], m["speed"]
        rows.append([
            f"`{m['file']}`", s["nq"], s["nv"], s["nu"], s["nbody"], s["njnt_hinge"],
            f"{s['n_torque_motor']} + {s['n_position_actuator']}", f"{s['total_mass_kg']:.2f}",
            f"{m['height']['height_m']:.3f}", f"{st['stood_s']:.2f}",
            f"{stiff['stood_s']:.0f}", f"{stiff['base_drift_xy_m'] * 1000:.0f}",
            f"{s['timestep_s'] * 1000:g}", f"{sp['steps_per_second']:,.0f}", f"{sp['realtime_factor']:.0f}",
        ])
    return table(["File", "nq", "nv", "nu", "Bodies", "Hinge joints", "Motors + position actuators", "Mass [kg]",
                  "Height [m]", "Stand, deploy gains [s]", "Stand, stiff gains [s]", "Drift, stiff gains [mm]",
                  "Time step [ms]", "Steps/s, 1 core", "Real-time factor"], rows)


def checks(audit: dict) -> str:
    rows = []
    for m in audit["models"]:
        mesh = m["meshes"]
        rows.append([
            f"`{m['file']}`",
            f"{m['inertia_source']['bodies_checked']} checked, {len(m['inertia_source']['invalid'])} invalid",
            f"{mesh['files_referenced']} files, {len(mesh['files_missing'])} missing, {mesh['bytes_on_disk'] / 1e6:.1f} MB",
            f"{mesh['faces']:,}",
            m["self_collision_default_pose"]["contacts"], m["self_collision_zero_pose"]["contacts"],
            m["summary"]["ngeom_robot"],
        ])
    return table(["File", "Inertia (source XML)", "Mesh files", "Mesh faces", "Self-contacts, default pose",
                  "Self-contacts, zero pose", "Robot geoms"], rows)


def joints(audit: dict, variant: str = "28dof") -> str:
    model = next(m for m in audit["models"] if m["variant"] == variant and m["format"] == "mjcf")
    rows = []
    for index, j in enumerate(model["joints"]):
        act = j["actuator"]
        limit = "none" if act is None else (f"±{act['ctrl_max']:g} N m" if act["type"] == "motor"
                                            else f"position {act['ctrl_min']:g} to {act['ctrl_max']:g} rad, kp {act['kp']:g}")
        rows.append([index, f"`{j['joint']}`", f"{j['lower_rad']:g}", f"{j['upper_rad']:g}", limit,
                     f"{j['armature']:g}", f"{j['damping']:g}", f"{j['frictionloss']:g}"])
    return table(["#", "Joint", "Lower [rad]", "Upper [rad]", "Actuator limit", "Armature [kg m²]", "Damping",
                  "Friction loss [N m]"], rows)


def urdf_mjcf(audit: dict) -> str:
    rows = []
    for c in audit["urdf_vs_mjcf"]:
        rows.append([
            c["variant"], c["urdf_moving_joints"], c["mjcf_hinge_joints"], f"{c['total_mass_urdf_xml_kg']:.3f}",
            f"{c['total_mass_mjcf_kg']:.3f}", f"{c['total_mass_urdf_raw_mujoco_load_kg']:.3f}",
            c["mismatch_count"], f"{c['body_position_max_difference_m'] * 1000:.6f}",
            ", ".join(f"{n} {k}" for k, n in c["collision_geoms_urdf"].items()),
            ", ".join(f"{n} {k}" for k, n in c["collision_geoms_mjcf"].items()),
        ])
    return table(["Variant", "URDF moving joints", "MJCF hinge joints", "Mass, URDF XML [kg]", "Mass, MJCF [kg]",
                  "Mass, URDF as MuJoCo loads it [kg]", "Value mismatches", "Largest body position difference [mm]",
                  "URDF collision geoms", "MJCF collision geoms"], rows)


def policies(evaluation: dict) -> str:
    rows = []
    for r in evaluation["results"]:
        s, t = r["summary"], r["timing"]
        e, w = s["mean_velocity_error_vx_vy_wz"], s["worst_mean_velocity_error_vx_vy_wz"]
        rows.append([
            f"`{r['policy_file'].split('robots/')[-1]}`", r["variant"],
            f"{t['name']}: {t['timestep_s'] * 1000:g} ms x {t['decimation']}, alpha {t['target_low_pass_alpha']:g}",
            s["episodes"], s["falls"], f"{e[0]:.3f}", f"{e[1]:.3f}", f"{e[2]:.3f}",
            f"{w[0]:.3f} / {w[1]:.3f} / {w[2]:.3f}",
            f"{s['torque_ratio_max']:.2f}", f"{s['torque_saturated_step_fraction'] * 100:.2f}",
            f"{s['velocity_ratio_max']:.2f}", f"{r['policy_latency_ms']:.3f}",
        ])
    return table(["Policy file", "Model", "Timing", "Episodes", "Falls", "Error vx [m/s]", "Error vy [m/s]",
                  "Error yaw rate [rad/s]", "Worst episode (vx / vy / yaw rate)", "Largest torque / limit",
                  "Steps with a saturated motor [%]", "Largest joint speed / limit", "Policy call [ms]"], rows)


def layout(evaluation: dict, robot: str = "rp1_24dof", config: str = "default") -> str:
    result = next(r for r in evaluation["results"]
                  if r["robot"] == robot and r["config"] == config and "layout" in r)
    rows = [[f"{row['start']} to {row['stop']}", row["field"], row["frame"], row["size"], f"`{row['source']}`"]
            for row in result["layout"]["observation"]]
    return table(["Input index", "Field", "Frame (0 = newest)", "Size", "Source"], rows)


def train(proof: dict) -> str:
    rows = [[key, s["tag"], s["samples"], f"{s['first_tenth_mean']:.4g}", f"{s['last_tenth_mean']:.4g}",
             f"{s['min']:.4g}", f"{s['max']:.4g}"] for key, s in proof["series"].items()]
    return table(["Series", "TensorBoard tag", "Samples", "Mean of first tenth", "Mean of last tenth", "Min", "Max"], rows)


def main() -> None:
    wanted = set(sys.argv[1:])
    audit, evaluation, proof = load("model_audit.json"), load("policy_eval.json"), load("train_proof.json")
    proof_eval = load("train_proof_sim2sim.json")
    sections = []
    if audit:
        sections += [("variants", variants(audit)), ("checks", checks(audit)), ("joints", joints(audit, "28dof")),
                     ("joints24", joints(audit, "24dof")), ("urdf_mjcf", urdf_mjcf(audit))]
    if evaluation:
        sections += [("policies", policies(evaluation)), ("layout", layout(evaluation)),
                     ("layout28", layout(evaluation, "rp1"))]
    if proof:
        sections += [("train", train(proof))]
    if proof_eval:
        sections += [("train_sim2sim", policies(proof_eval))]
    for name, text in sections:
        if not wanted or name in wanted:
            print(f"### {name}\n\n{text}\n")


if __name__ == "__main__":
    main()
