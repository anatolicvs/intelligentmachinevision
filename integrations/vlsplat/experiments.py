"""CPU experiments of the lesson: run them, write results/results.json and the figures in figures/.

    CUDA_VISIBLE_DEVICES= PYTHONNOUSERSITE=1 .pixi/envs/pora/bin/python -m integrations.vlsplat.experiments
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from integrations.vlsplat import gate, graph, lift  # noqa: E402

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
RES = HERE / "results"


def exp_lifting() -> dict:
    """Stage 1 on the toy scene: with and without ProtoNCE, three seeds each."""
    out = {}
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for use_c, color in ((True, "tab:blue"), (False, "tab:red")):
        finals, groups = [], []
        for seed in range(3):
            r = lift.train_toy_lifting(iters=300, seed=seed, use_contrastive=use_c)
            it, pur, ng = zip(*r["history"])
            ax.plot(it, pur, color=color, alpha=0.8, label=("with" if use_c else "without") + " ProtoNCE"
                    if seed == 0 else None)
            finals.append(pur[-1])
            groups.append(ng[-1])
        out["with_protonce" if use_c else "without_protonce"] = {"purity_final": finals, "groups_used": groups}
    ax.set_xlabel("iteration")
    ax.set_ylabel("purity (6 objects)")
    ax.set_ylim(0, 1.02)
    ax.legend()
    ax.set_title("Toy lifting: 12 views, random local mask ids")
    fig.tight_layout()
    fig.savefig(FIG / "toy_lifting.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out


def toy_table() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A toy 'table': a flat top (300), four long legs (4 x 40), 12 stray points, a far fragment (25)."""
    rng = np.random.default_rng(0)
    top = np.c_[rng.uniform(-0.6, 0.6, 300), rng.uniform(-0.3, 0.3, 300), 0.75 + rng.normal(0, 0.005, 300)]
    legs = np.vstack([np.c_[np.full(40, x) + rng.normal(0, 0.01, 40), np.full(40, y) + rng.normal(0, 0.01, 40),
                            rng.uniform(0, 0.72, 40)] for x in (-0.55, 0.55) for y in (-0.25, 0.25)])
    stray = rng.uniform([-1, -1, 0], [1, 1, 1], (12, 3))
    far = rng.normal(0, 0.02, (25, 3)) + [2.0, 0.0, 0.4]
    mu = np.vstack([top, legs, stray, far])
    n_top, n_legs = len(top), len(legs)
    scale = np.full((len(mu), 3), 0.02)
    scale[:n_top] = [0.05, 0.05, 0.005]          # flat splats on the top
    scale[n_top:n_top + n_legs] = [0.01, 0.01, 0.05]  # long splats along the legs
    cov = graph.covariance(scale, np.tile([1.0, 0, 0, 0], (len(mu), 1)))
    return mu, scale, cov


def exp_graph() -> dict:
    """Anisotropic edges and the ROI crop on the toy table."""
    mu, scale, cov = toy_table()
    out = {}
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, (name, c, tol) in zip(axes, (("isotropic, same volume", None, 0.5), ("anisotropic, u = 0.5", cov, 0.5),
                                         ("anisotropic, u = 0", cov, 0.0))):
        # isotropic: a sphere with the volume of the ellipsoid (radius = geometric mean of the three scales)
        cv = c if c is not None else np.einsum("n,ij->nij", np.cbrt(np.prod(scale ** 2, 1)), np.eye(3))
        box, keep, lab = graph.roi_box(mu, cv, k=4, tolerance=tol)
        n_comp = len(np.unique(lab))
        out[name] = {"components": int(n_comp), "kept": int(keep.sum()), "of": len(mu),
                     "far_fragment_kept": int(keep[-25:].sum()), "box_x": [float(box[0, 0]), float(box[1, 0])]}
        ax.scatter(mu[keep, 0], mu[keep, 2], s=3, c="tab:blue", label="kept")
        ax.scatter(mu[~keep, 0], mu[~keep, 2], s=6, c="tab:red", label="dropped")
        ax.add_patch(plt.Rectangle((box[0, 0], box[0, 2]), box[1, 0] - box[0, 0], box[1, 2] - box[0, 2],
                                   fill=False, ec="k"))
        ax.set_title(f"{name}: {n_comp} pieces")
        ax.set_xlabel("x [m]")
        ax.set_aspect("equal")
    axes[0].set_ylabel("z [m]")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "anisotropic_roi.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out


def exp_gate() -> dict:
    """CLIP gate on the toy chair node, then 30 rounds of the Eq. 6 update with the final gates."""
    node = gate.toy_node()
    t0 = time.time()
    q, hist = gate.optimize_toy_gates(node)
    secs = time.time() - t0
    kind = node["kind"][node["kind"] != "in"]
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.2))
    for ax, (title, g, add) in zip(axes[:3], (("G_in only (base)", None, False),
                                              ("gates at 0.5 (start)", torch.full((7,), 0.5), True),
                                              ("gates after 40 steps", torch.as_tensor(q), True))):
        ax.imshow(gate.render_view(node, 0.3, 1.0, g, size=96, include_add=add).detach().numpy())
        ax.set_title(title)
        ax.axis("off")
    axes[3].bar(range(7), q, color=["tab:brown" if k == "add_true" else "tab:blue" for k in kind])
    axes[3].axhline(0.7, color="k", ls="--", lw=1)
    axes[3].set_title("gates (brown: legs, blue: blobs)")
    axes[3].set_ylim(0, 1)
    axes[4].plot(hist)
    axes[4].set_title("L = -mean(sim gated - sim base)")
    axes[4].set_xlabel("Adam step")
    fig.tight_layout()
    fig.savefig(FIG / "toy_gate.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    rng = np.random.default_rng(1)
    c = rng.normal(size=16)
    c /= np.linalg.norm(c)
    starts = np.array([0.9, 0.5, 0.0, -0.5])
    feats = []
    for a in starts:  # unit vectors with the given cosine to c
        r = rng.normal(size=16)
        r -= (r @ c) * c
        feats.append(a * c + np.sqrt(1 - a * a) * r / np.linalg.norm(r))
    feats = np.array(feats)
    traj = {}
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for gval, ls in ((0.9, "-"), (0.4, "--")):
        f = feats.copy()
        cos = [f @ c]
        for _ in range(30):
            f = gate.feature_update(f, c, np.full(len(f), gval))
            cos.append(f @ c / np.linalg.norm(f, axis=1))
        cos = np.array(cos)
        traj[f"gate_{gval}"] = {"start": starts.tolist(), "after_1": cos[1].round(4).tolist(),
                                "after_30": cos[-1].round(4).tolist()}
        for i in range(len(starts)):
            ax.plot(cos[:, i], ls=ls, color=f"C{i}", label=f"q={gval}, start {starts[i]}" if gval == 0.9 else None)
    ax.axhline(0.95, color="k", lw=0.5)
    ax.axhline(0.05, color="k", lw=0.5)
    ax.set_xlabel("refinement round")
    ax.set_ylabel("cos(f, c)")
    ax.set_title("Eq. 6: solid q = 0.9 (attract), dashed q = 0.4 (repel)")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "eq6_rounds.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    return {"gates": {k: [round(float(x), 3) for x in q[kind == k]] for k in ("add_true", "add_false")},
            "loss_first_last": [round(hist[0], 5), round(hist[-1], 5)], "seconds": round(secs, 1),
            "eq6_trajectories": traj}


def exp_exercises() -> dict:
    """Answers of exercises 1 and 3: a tolerance sweep on the toy table and a warm-start sweep of the toy gate."""
    mu, _, cov = toy_table()
    sweep = {}
    for u in (0.0, 0.25, 0.5, 0.75, 1.0):
        _, keep, lab = graph.roi_box(mu, cov, k=4, tolerance=u)
        sweep[str(u)] = {"alpha": round(graph.alpha_from_tolerance(u), 4), "pieces": int(len(np.unique(lab))),
                         "kept": int(keep.sum()), "far_fragment_kept": int(keep[-25:].sum())}
    node = gate.toy_node()
    kind = node["kind"][node["kind"] != "in"]
    warm = {}
    for w in (0.1, 0.5, 0.9):
        q, _ = gate.optimize_toy_gates(node, warm_start=w)
        warm[str(w)] = {k: [round(float(x), 3) for x in q[kind == k]] for k in ("add_true", "add_false")}
    return {"tolerance_sweep": sweep, "gate_warm_start": warm}


def main() -> None:
    torch.manual_seed(0)
    FIG.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)
    res = {"lifting": exp_lifting(), "graph": exp_graph(), "gate": exp_gate(), "exercises": exp_exercises(),
           "torch": torch.__version__, "numpy": np.__version__}
    (RES / "results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
