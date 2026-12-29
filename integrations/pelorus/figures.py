"""Figure of the lesson: the true path, the paths of Pelorus and our filter, and the error over time (seed 0).

    $PELORUS_HOME/venv/bin/python -m integrations.pelorus.figures
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from integrations.pelorus import benchmark  # noqa: E402
from integrations.plain_slam import metrics  # noqa: E402

NAMES = {"pelorus": ("Pelorus", "#1f5fa8"), "filter": ("our filter", "#db6a2a")}


def main() -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.25, 1]})
    for method, (label, color) in NAMES.items():
        r = dict(np.load(benchmark.HOME / "runs" / f"{method}_seed0.npz"))
        ref, _ = metrics.interpolate_poses(r["truth"][:, 0], r["truth"][:, 1:4], r["truth"][:, 4:8], r["t"])
        e = metrics.ate(r["p"], ref)
        if method == "pelorus":
            a.plot(ref[:, 0], ref[:, 1], color="#1b1b1b", lw=4, alpha=0.25, label="truth")
        a.plot(e["aligned"][:, 0], e["aligned"][:, 1], color=color, lw=1.2, label=label)
        b.plot(r["t"] - r["truth"][0, 0], 100 * e["errors"], color=color, lw=1.2, label=label)
    a.set(xlabel="x (m)", ylabel="y (m)", title="Path from above, 132 m in 2 laps", aspect="equal")
    b.set(xlabel="time (s)", ylabel="position error (cm)", title="Error after alignment", ylim=(0, None))
    for ax in (a, b):
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    a.legend(frameon=False, loc="center")
    b.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(benchmark.HERE / "assets" / "paths_and_error.png", dpi=130)


if __name__ == "__main__":
    main()
