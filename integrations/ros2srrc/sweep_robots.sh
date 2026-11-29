#!/bin/bash
# Run the motion check and the upstream demo program for each of the 15 ros2srrc robots (ours).
#
#   bash integrations/ros2srrc/sweep_robots.sh             # modes mock and gz
#   bash integrations/ros2srrc/sweep_robots.sh mock        # one mode
#
# For each robot package the script takes the first configuration without an end-effector
# (`ee: "none"` in PACKAGE/config/configurations.yaml) and calls run_check.sh.
#
# Variables:
#   OUT      output directory. Default $IMV_LOGS/ros2srrc/sweep_JOB (IMV_LOGS default: logs/ of the repository)
#   ROBOTS   robot names, separated by spaces. Default: all 15
# Outputs: OUT/sweep.tsv (one row for each robot and mode) and OUT/ROBOT/MODE/ (logs and reports).
# Exit status: 0 = each row is PASS. 1 = one or more rows are FAIL. 2 = setup error.

set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
source "$HERE/env.sh" || exit 2
MODES=("$@"); [[ ${#MODES[@]} == 0 ]] && MODES=(mock gz)
OUT=${OUT:-${IMV_LOGS:-$REPO/logs}/ros2srrc/sweep_${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)}}
mkdir -p "$OUT"
SWEEP_OUT=$OUT

# Rows "robot package config": the first configuration without an end-effector of each package.
mapfile -t ROWS < <(python - "$HERE" "$REPO/third_party/ros2srrc/packages" <<'PY'
import pathlib, sys, yaml
for package in sorted(pathlib.Path(sys.argv[2]).glob("ros2srrc_*")):
    entries = yaml.safe_load((package / "config" / "configurations.yaml").read_text())["Configurations"]
    bare = [e for e in entries if e["ee"] == "none"]
    if bare:
        print(bare[0]["rob"], package.name, bare[0]["ID"])
PY
)
[[ ${#ROWS[@]} -gt 0 ]] || { echo "[srrc_sweep] no robot package found" >&2; exit 2; }

TABLE=$SWEEP_OUT/sweep.tsv
printf 'robot\tconfig\tmode\tcheck\tsteps_ok\tmax_joint_error_rad\tmax_position_error_m\tfirst_bad_step\tprogram\tprogram_steps\tprogram_wall_s\n' > "$TABLE"
bad=0
for row in "${ROWS[@]}"; do
    read -r robot package config <<< "$row"
    if [[ -n ${ROBOTS:-} && " $ROBOTS " != *" $robot "* ]]; then continue; fi
    for mode in "${MODES[@]}"; do
        dir=$SWEEP_OUT/$robot/$mode
        mkdir -p "$SWEEP_OUT/$robot"
        echo "[srrc_sweep] $robot ($package $config), mode $mode"
        OUT=$dir PACKAGE=$package CONFIG=$config PROGRAM=${robot}_demo bash "$HERE/run_check.sh" "$mode" > "$dir.log" 2>&1
        python - "$dir" "$robot" "$config" "$mode" >> "$TABLE" <<'PY'
import json, pathlib, sys
directory, robot, config, mode = pathlib.Path(sys.argv[1]), *sys.argv[2:5]
check = json.loads((directory / "check_report.json").read_text()) if (directory / "check_report.json").is_file() else None
program = json.loads((directory / "program_report.json").read_text()) if (directory / "program_report.json").is_file() else None
row = [robot, config, mode]
if check is None:
    row += ["FAIL", "0 of 0", "", "", "no report"]
else:
    steps = check["steps"]
    joint = [s["max_abs_joint_error_rad"] for s in steps if s["max_abs_joint_error_rad"] is not None]
    position = [s["position_error_m"] for s in steps if s["position_error_m"] is not None]
    first_bad = next((f"{i} {s['name']}: {s['result']}" for i, s in enumerate(steps, 1) if not s["passed"]), "")
    row += [check["verdict"], f"{sum(s['passed'] for s in steps)} of {len(steps)}",
            f"{max(joint):.2e}" if joint else "", f"{max(position):.2e}" if position else "",
            first_bad or check["error"]]
if program is None:
    row += ["FAIL", "", ""]
else:
    row += [program["verdict"], f"{program['steps_ok']} of {program['expected_steps']}", f"{program['wall_time_s']:.1f}"]
print("\t".join(row))
PY
        tail -n 1 "$TABLE" | sed 's/^/[srrc_sweep] /'
        tail -n 1 "$TABLE" | awk -F'\t' '$4 != "PASS" || $9 != "PASS" { exit 1 }' || bad=$((bad + 1))
    done
done
echo "[srrc_sweep] table $TABLE"
column -t -s $'\t' "$TABLE" | cut -c1-240 | sed 's/^/[srrc_sweep] /'
rows=$(( $(wc -l < "$TABLE") - 1 ))
echo "[srrc_sweep] SUMMARY $(( rows - bad )) of $rows rows PASS (check and program)"
[[ $bad == 0 ]] || exit 1
