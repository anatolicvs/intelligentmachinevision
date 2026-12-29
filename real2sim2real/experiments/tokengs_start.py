"""PSNR, SSIM, depth error and seconds of recon.gsplat after 250 to 7,000 steps, from two kinds of start: depth points, or the
3D Gaussians of TokenGS. Same scene, same loss, same hidden photos.

    PYTHON -m real2sim2real.experiments.tokengs_start network RUN_FOLDER OUT      (environment tokengs)
    PYTHON -m real2sim2real.experiments.tokengs_start RUN_FOLDER START OUT        (environment gsplat; START: depth, tokengs0, tokengs5, ...)
    PYTHON -m real2sim2real.experiments.tokengs_start table OUT                writes results/tokengs_start.json

RUN_FOLDER/scene needs the stages capture and metric. The number behind tokengs is the number of tuning steps of the network.
"""
import json
import sys
from pathlib import Path

STEPS, TUNING = (250, 500, 1000, 3000, 7000), (0, 5, 15, 50)


def network(run: Path, out: Path) -> None:
    from ..plugins import recon_tokengs
    params = {"max_side": 640, "test_every": 8}
    (out / "warm").mkdir(parents=True, exist_ok=True)
    recon_tokengs.run(run / "scene", out / "warm", {**params, "steps": 1})  # the first call loads and warms up
    for tuning in TUNING:
        folder = out / f"tokengs{tuning}"
        folder.mkdir(exist_ok=True)
        print("network", tuning, recon_tokengs.run(run / "scene", folder, {**params, "steps": tuning}), flush=True)


def train(run: Path, start: str, out: Path) -> None:
    from ..plugins import recon_gsplat
    for steps in STEPS:
        folder = out / f"{start}_{steps}"
        folder.mkdir(parents=True, exist_ok=True)
        params = {"steps": steps, "max_side": 960, "depth_weight": 0.05, "init_points": 300_000, "test_every": 8, "sh_degree": 3}
        if start != "depth":
            params["init_from"] = str(out / start / "splat.ply")
        print(start, steps, recon_gsplat.run(run / "scene", folder, params), flush=True)
        (folder / "splat.ply").unlink()                                    # only the numbers count here


def table(out: Path) -> None:
    rows, nets = [], {n: json.loads((out / f"tokengs{n}/metrics.json").read_text()) for n in TUNING}
    for start in ("depth", *(f"tokengs{n}" for n in TUNING)):
        first = 0.0 if start == "depth" else nets[int(start[7:])]["fit_seconds"]
        for steps in STEPS:
            m = json.loads((out / f"{start}_{steps}/metrics.json").read_text())
            median = [r["depth_absrel_median"] for r in m["per_test_frame"] if r["depth_absrel_median"] is not None]
            rows.append({"start": start, "steps": steps, "psnr": round(m["psnr_mean"], 2), "ssim": round(m["ssim_mean"], 3),
                         "seconds_with_network": round(first + m["fit_seconds"], 1), "depth_error_mean": round(m["depth_absrel_mean"], 3),
                         "depth_error_median": round(sum(median) / len(median), 3), "gaussians": m["n_gaussians"], "gpu": m["gpu"]})
            print(rows[-1])
    alone = [{"tuning_steps": n, "psnr": round(m["psnr_mean"], 2), "seconds": round(m["fit_seconds"], 1), "gaussians": m["n_gaussians"],
              "peak_gb": round(m["peak_mem_gb"], 1)} for n, m in nets.items()]
    print(*alone, sep="\n")
    file = Path(__file__).parents[1] / "results/tokengs_start.json"
    file.write_text(json.dumps({"what": "phone table, 14 hidden photos at 480 x 640: recon.tokengs alone, then recon.gsplat from two kinds of start",
                                "network_alone": alone, "rows": rows}, indent=1) + "\n")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "table":
        table(Path(a[1]))
    elif a[0] == "network":
        network(Path(a[1]), Path(a[2]))
    else:
        train(Path(a[0]), a[1], Path(a[2]))
