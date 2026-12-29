"""Lecture 16, graph-based SLAM: code that is not a task (ours).

- PoseGraph: the graph as NumPy arrays (poses, edges, measurements, information matrices).
- read_g2o, write_g2o: the g2o text format (EDGE_SE2, VERTEX_SE2).
- DATASETS, load_dataset, fetch_dataset: public 2D pose graphs in the data folder DATA_DIR.
- simulate_manhattan, add_false_loops: a simulated pose graph with ground truth and optional false loop closures.
- ate_rmse: the trajectory error after a rigid alignment.
- plot_graph: draw a trajectory with its loop closures.

exercise.py and solution.py load this module with course.sibling(__file__, "helpers").
Reused repository code: the SE(2) functions of PoRA ch14/slam_utils.py (wrap_angle, se2_compose), file PORA_SLAM_UTILS.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import os
import pathlib
import shutil
import sys
import tempfile
import urllib.request

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
# PoRA ch14/slam_utils.py: the copy in pora_solutions/ if it exists, else the same file in the submodule
# third_party/pora-exercises. The public copy of this repository has only the submodule.
_PORA_FILES = (REPO / "pora_solutions" / "ch14" / "slam_utils.py",
               REPO / "third_party" / "pora-exercises" / "ch14" / "slam_utils.py")
PORA_SLAM_UTILS = next((p for p in _PORA_FILES if p.is_file()), _PORA_FILES[-1])

# Downloads stay outside git, in the large-data folder IMV_DATA (default ~/imv_data).
# MR_POSE_GRAPHS overrides the folder.
IMV_DATA = pathlib.Path(os.environ.get("IMV_DATA", "~/imv_data")).expanduser()
DATA_DIR = pathlib.Path(os.environ.get("MR_POSE_GRAPHS", IMV_DATA / "mobile_robotics" / "datasets" / "pose_graphs_g2o"))

ODOMETRY, LOOP, FALSE_LOOP = 0, 1, 2          # edge kinds


def _load_pora_slam_utils():
    """Import PORA_SLAM_UTILS (a plain file, not a package) under a unique module name."""
    name = "mobile_robotics.lecture16_graph_slam.pora_slam_utils"
    if name in sys.modules:
        return sys.modules[name]
    if not PORA_SLAM_UTILS.is_file():
        raise ImportError(f"{PORA_SLAM_UTILS} is missing. Get it with: "
                          "git submodule update --init --depth 1 third_party/pora-exercises")
    spec = importlib.util.spec_from_file_location(name, PORA_SLAM_UTILS)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


slam_utils = _load_pora_slam_utils()


# ----------------------------------------------------------------------------------------------------------------
# SE(2) on arrays
# ----------------------------------------------------------------------------------------------------------------

def wrap(a):
    """Angles into [-pi, pi). The formula of slam_utils.wrap_angle (third_party/pora-exercises/ch14/slam_utils.py:9) on arrays."""
    return slam_utils.wrap_angle(np.asarray(a, dtype=float))


def se2_compose(a, b):
    """a (+) b for arrays of poses (..., 3): the pose b, given in the frame of a, expressed in the world frame."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    c, s = np.cos(a[..., 2]), np.sin(a[..., 2])
    return np.stack([a[..., 0] + c * b[..., 0] - s * b[..., 1],
                     a[..., 1] + s * b[..., 0] + c * b[..., 1],
                     wrap(a[..., 2] + b[..., 2])], axis=-1)


def se2_between(a, b):
    """a^-1 (+) b for arrays of poses (..., 3): the pose b seen from the pose a."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    c, s = np.cos(a[..., 2]), np.sin(a[..., 2])
    dx, dy = b[..., 0] - a[..., 0], b[..., 1] - a[..., 1]
    return np.stack([c * dx + s * dy, -s * dx + c * dy, wrap(b[..., 2] - a[..., 2])], axis=-1)


# ----------------------------------------------------------------------------------------------------------------
# The pose graph
# ----------------------------------------------------------------------------------------------------------------

@dataclasses.dataclass
class PoseGraph:
    """A 2D pose graph as arrays.

    poses  (n, 3)     initial guess of each node: x, y, theta
    i, j   (m,)       edge m connects node i[m] to node j[m]
    z      (m, 3)     measurement of edge m: the pose of node j seen from node i
    info   (m, 3, 3)  information matrix Omega of edge m (inverse covariance)
    truth  (n, 3)     true poses, or None (public data sets have no ground truth)
    kind   (m,)       ODOMETRY (j = i + 1), LOOP, or FALSE_LOOP (an injected wrong loop closure)
    """

    poses: np.ndarray
    i: np.ndarray
    j: np.ndarray
    z: np.ndarray
    info: np.ndarray
    truth: np.ndarray | None = None
    kind: np.ndarray | None = None
    name: str = ""

    def __post_init__(self):
        self.poses = np.asarray(self.poses, dtype=float).reshape(-1, 3)
        self.i = np.asarray(self.i, dtype=np.int64).ravel()
        self.j = np.asarray(self.j, dtype=np.int64).ravel()
        self.z = np.asarray(self.z, dtype=float).reshape(-1, 3)
        self.info = np.asarray(self.info, dtype=float).reshape(-1, 3, 3)
        if self.kind is None:
            self.kind = np.where(self.j == self.i + 1, ODOMETRY, LOOP)
        self.kind = np.asarray(self.kind, dtype=np.int64).ravel()
        m = len(self.i)
        if not (len(self.j) == len(self.z) == len(self.info) == len(self.kind) == m):
            raise ValueError("i, j, z, info and kind need one entry per edge")
        if m and (min(self.i.min(), self.j.min()) < 0 or max(self.i.max(), self.j.max()) >= len(self.poses)):
            raise ValueError("an edge refers to a node that does not exist")

    @property
    def n_poses(self) -> int:
        return len(self.poses)

    @property
    def n_edges(self) -> int:
        return len(self.i)

    def subset(self, keep: np.ndarray) -> "PoseGraph":
        """The same nodes with only the edges where `keep` is True."""
        keep = np.asarray(keep, bool)
        return PoseGraph(self.poses.copy(), self.i[keep], self.j[keep], self.z[keep], self.info[keep],
                         None if self.truth is None else self.truth.copy(), self.kind[keep], self.name)


def odometry_guess(i, j, z, n: int, start=(0.0, 0.0, 0.0)) -> np.ndarray:
    """Chain the odometry edges (t -> t + 1) from `start`. It uses slam_utils.se2_compose of PoRA chapter 14."""
    step = {}
    for a, b, zz in zip(np.asarray(i), np.asarray(j), np.asarray(z, float)):
        if b == a + 1 and a not in step:
            step[int(a)] = zz
    x = np.zeros((n, 3))
    x[0] = start
    for t in range(n - 1):
        if t not in step:
            raise ValueError(f"no odometry edge {t} -> {t + 1}; give the initial guess as VERTEX_SE2 lines")
        x[t + 1] = slam_utils.se2_compose(x[t], step[t])
    return x


# ----------------------------------------------------------------------------------------------------------------
# g2o files
# ----------------------------------------------------------------------------------------------------------------

def read_g2o(path: str | os.PathLike, name: str = "") -> PoseGraph:
    """Read EDGE_SE2 and VERTEX_SE2 lines of a g2o file. Other lines are skipped.

    EDGE_SE2 i j dx dy dtheta I11 I12 I13 I22 I23 I33: the information matrix is given as its upper triangle.
    Node ids are mapped to 0 .. n-1 in sorted order. If a node has no VERTEX_SE2 line, the initial guess
    of all nodes comes from the odometry chain.
    """
    vertices, edges = {}, []
    with open(path, encoding="ascii") as f:
        for line in f:
            t = line.split()
            if not t:
                continue
            if t[0] == "VERTEX_SE2":
                vertices[int(t[1])] = [float(v) for v in t[2:5]]
            elif t[0] == "EDGE_SE2":
                edges.append((int(t[1]), int(t[2]), [float(v) for v in t[3:12]]))
    ids = sorted(set(vertices) | {e[0] for e in edges} | {e[1] for e in edges})
    index = {k: n for n, k in enumerate(ids)}
    i = np.array([index[e[0]] for e in edges], dtype=np.int64)
    j = np.array([index[e[1]] for e in edges], dtype=np.int64)
    vals = np.array([e[2] for e in edges], dtype=float).reshape(-1, 9)
    z = vals[:, :3]
    u = vals[:, 3:]
    info = np.stack([np.stack([u[:, 0], u[:, 1], u[:, 2]], -1),
                     np.stack([u[:, 1], u[:, 3], u[:, 4]], -1),
                     np.stack([u[:, 2], u[:, 4], u[:, 5]], -1)], axis=1)
    if len(vertices) == len(ids):
        poses = np.array([vertices[k] for k in ids], dtype=float)
    else:
        poses = odometry_guess(i, j, z, len(ids))
    return PoseGraph(poses, i, j, z, info, name=name or pathlib.Path(path).stem)


def write_g2o(graph: PoseGraph, path: str | os.PathLike, poses: np.ndarray | None = None) -> None:
    """Write VERTEX_SE2 and EDGE_SE2 lines (g2o format). `poses` replaces the initial guess if given."""
    x = graph.poses if poses is None else np.asarray(poses, float)
    with open(path, "w", encoding="ascii") as f:
        for k, p in enumerate(x):
            f.write(f"VERTEX_SE2 {k} {p[0]:.9g} {p[1]:.9g} {p[2]:.9g}\n")
        for a, b, zz, om in zip(graph.i, graph.j, graph.z, graph.info):
            upper = (om[0, 0], om[0, 1], om[0, 2], om[1, 1], om[1, 2], om[2, 2])
            f.write(f"EDGE_SE2 {a} {b} {zz[0]:.9g} {zz[1]:.9g} {zz[2]:.9g} " + " ".join(f"{v:.9g}" for v in upper) + "\n")


# ----------------------------------------------------------------------------------------------------------------
# Public data sets (2D pose graphs, g2o format)
# ----------------------------------------------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class Dataset:
    name: str
    file: str          # path below DATA_DIR
    url: str
    sha256: str
    poses: int
    edges: int
    source: str


_CARLONE = "https://www.dropbox.com/s/{}?dl=1"          # links of https://lucacarlone.mit.edu/datasets/
_SE_SYNC = "https://raw.githubusercontent.com/david-m-rosen/SE-Sync/9b631b6b82d8aa7d32ab846412ae1c070412b7b6/data/{}"

DATASETS = {d.name: d for d in [
    Dataset("intel", "carlone/input_INTEL_g2o.g2o", _CARLONE.format("vcz8cag7bo0zlaj/input_INTEL_g2o.g2o"),
            "e648e42b1f24ab01cce76f56c8d8dad0b606f712afe2b92356bf26f195c602be", 1228, 1483,
            "Intel Research Lab, Seattle; raw data D. Haehnel; graph from L. Carlone's data set page"),
    Dataset("mit", "carlone/input_MITb_g2o.g2o", _CARLONE.format("d8fcn1jg1mebx8f/input_MITb_g2o.g2o"),
            "e5922be0d0689c7a5bc04c58adf3a8e697e240bdd7691cc4218470eaf92956eb", 808, 827,
            "MIT Killian Court; graph from L. Carlone's data set page (same bytes as SE-Sync data/MIT.g2o)"),
    Dataset("m3500", "carlone/input_M3500_g2o.g2o", _CARLONE.format("gmdzo74b3tzvbrw/input_M3500_g2o.g2o"),
            "1883593980e602b11bd0ba95799c969e59ee8a6892bdb2a3a48f495459efe9d8", 3500, 5453,
            "Manhattan world M3500 (Olson et al. 2006); graph from L. Carlone's data set page"),
    Dataset("m3500_sesync", "se_sync/manhattan.g2o", _SE_SYNC.format("manhattan.g2o"),
            "6ae8d30971720c1af24a00c4b2dd5c5ddafbbbe488bfc771145c47decbffb248", 3500, 5453,
            "M3500 with other information matrices; SE-Sync repository, data/manhattan.g2o"),
    Dataset("csail", "se_sync/CSAIL.g2o", _SE_SYNC.format("CSAIL.g2o"),
            "66d99ac857a9849d814d214a9ebd0d4876d5d40f0a37be9330c1ff6e6e9daaa6", 1045, 1172,
            "MIT CSAIL building; SE-Sync repository, data/CSAIL.g2o"),
    Dataset("city10000", "se_sync/city10000.g2o", _SE_SYNC.format("city10000.g2o"),
            "df5988994339e990be198a36e7f640e31a5a1b26df3ed400363fafc49d5ca630", 10000, 20687,
            "City10000; SE-Sync repository, data/city10000.g2o"),
    Dataset("ais2klinik", "se_sync/ais2klinik.g2o", _SE_SYNC.format("ais2klinik.g2o"),
            "e388ebd8523987c1004082d7eaeb5e6fb640b773d05ccebeef1ce1e8df64e1e7", 15115, 16727,
            "ais2klinik; SE-Sync repository, data/ais2klinik.g2o"),
]}


def dataset_path(name: str) -> pathlib.Path:
    return DATA_DIR / DATASETS[name].file


def have_dataset(name: str) -> bool:
    return dataset_path(name).is_file()


def sha256_of(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_dataset(name: str) -> PoseGraph:
    """Read one public data set. It checks the node and edge counts against DATASETS."""
    d = DATASETS[name]
    g = read_g2o(dataset_path(name), name=name)
    if (g.n_poses, g.n_edges) != (d.poses, d.edges):
        raise ValueError(f"{name}: {g.n_poses} poses, {g.n_edges} edges; expected {d.poses}, {d.edges}")
    return g


def fetch_dataset(name: str, timeout: float = 120.0) -> pathlib.Path:
    """Download one data set into DATA_DIR if it is missing, and check its sha256. Returns the path."""
    d, path = DATASETS[name], dataset_path(name)
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        with urllib.request.urlopen(d.url, timeout=timeout) as response:        # noqa: S310 (fixed https URLs)
            shutil.copyfileobj(response, tmp)
    digest = sha256_of(tmp.name)
    if digest != d.sha256:
        os.unlink(tmp.name)
        raise ValueError(f"{name}: sha256 {digest} does not match {d.sha256}")
    os.replace(tmp.name, path)
    return path


# ----------------------------------------------------------------------------------------------------------------
# Simulated pose graphs with ground truth
# ----------------------------------------------------------------------------------------------------------------

def simulate_manhattan(n_poses: int = 500, seed: int = 0, grid: int = 12, p_turn: float = 0.25,
                       p_loop: float = 0.5, min_gap: int = 20,
                       odometry_sigma=(0.05, 0.05, np.deg2rad(1.0)),
                       loop_sigma=(0.05, 0.05, np.deg2rad(1.0))) -> PoseGraph:
    """A robot walks on a grid of grid x grid cells (1 m apart), one cell per step, and turns at random.

    Odometry edges join consecutive poses. A loop closure joins pose t to an earlier pose k in the same cell
    (t - k >= min_gap) with probability p_loop. Each measurement is the true relative pose plus Gaussian noise
    with the given standard deviations (m, m, rad). The initial guess is the odometry chain from the true start.
    The idea follows the Manhattan world of Olson et al. (2006); the numbers are ours.
    """
    rng = np.random.default_rng(seed)
    moves = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]])
    cell, heading = np.array([grid // 2, grid // 2]), 0
    cells = np.zeros((n_poses, 2), dtype=np.int64)
    headings = np.zeros(n_poses, dtype=np.int64)
    cells[0] = cell
    for t in range(1, n_poses):
        if rng.random() < p_turn:
            heading = (heading + rng.choice([1, 3])) % 4
        for turn in (0, 1, 3, 2):                                # straight, left, right, back: first move inside
            h = (heading + turn) % 4
            nxt = cell + moves[h]
            if 0 <= nxt[0] < grid and 0 <= nxt[1] < grid:
                heading, cell = h, nxt
                break
        cells[t], headings[t] = cell, heading
    truth = np.column_stack([cells.astype(float), wrap(headings * (np.pi / 2))])

    i, j = list(range(n_poses - 1)), list(range(1, n_poses))
    visits: dict[tuple[int, int], list[int]] = {}
    for t in range(n_poses):
        key = (int(cells[t, 0]), int(cells[t, 1]))
        for k in visits.get(key, []):
            if t - k >= min_gap and rng.random() < p_loop:
                i.append(k)
                j.append(t)
        visits.setdefault(key, []).append(t)
    i, j = np.array(i), np.array(j)
    kind = np.where(j == i + 1, ODOMETRY, LOOP)
    sigma = np.where(kind[:, None] == ODOMETRY, np.asarray(odometry_sigma, float), np.asarray(loop_sigma, float))
    z = se2_between(truth[i], truth[j]) + rng.normal(size=(len(i), 3)) * sigma
    z[:, 2] = wrap(z[:, 2])
    info = np.zeros((len(i), 3, 3))
    info[:, [0, 1, 2], [0, 1, 2]] = 1.0 / sigma ** 2
    poses = odometry_guess(i, j, z, n_poses, start=truth[0])
    return PoseGraph(poses, i, j, z, info, truth=truth, kind=kind, name=f"manhattan_n{n_poses}_s{seed}")


def add_false_loops(graph: PoseGraph, count: int, seed: int = 0, min_gap: int = 20) -> PoseGraph:
    """Append `count` wrong loop closures (kind FALSE_LOOP) between random poses at least min_gap steps apart.

    Each one claims that the two poses are at the same place: translation N(0, sigma) with the sigma of a true
    loop closure, and a random heading in [-pi, pi). It copies the information matrix of a random true loop
    closure, so the front end is as sure of it as of a true one.
    """
    rng = np.random.default_rng(seed)
    n = graph.n_poses
    if count <= 0:
        return graph.subset(np.ones(graph.n_edges, bool))
    loops = np.flatnonzero(graph.kind == LOOP)
    source = loops if len(loops) else np.arange(graph.n_edges)
    pick = rng.choice(source, size=count)
    info = graph.info[pick]
    sigma_xy = 1.0 / np.sqrt(np.maximum(info[:, [0, 1], [0, 1]], 1e-12))
    a, b = np.empty(count, dtype=np.int64), np.empty(count, dtype=np.int64)
    k = 0
    while k < count:                                             # uniform pairs with |a - b| >= min_gap
        p, q = rng.integers(0, n, size=2)
        if abs(int(p) - int(q)) >= min_gap:
            a[k], b[k] = min(p, q), max(p, q)
            k += 1
    z = np.column_stack([rng.normal(size=(count, 2)) * sigma_xy, rng.uniform(-np.pi, np.pi, count)])
    return PoseGraph(graph.poses.copy(), np.concatenate([graph.i, a]), np.concatenate([graph.j, b]),
                     np.vstack([graph.z, z]), np.concatenate([graph.info, info]), graph.truth,
                     np.concatenate([graph.kind, np.full(count, FALSE_LOOP)]), graph.name + f"_false{count}")


# ----------------------------------------------------------------------------------------------------------------
# Trajectory error
# ----------------------------------------------------------------------------------------------------------------

def align_rigid(est: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The rotation R (2 x 2) and translation t that move the positions of `est` closest to `ref` (least squares)."""
    a, b = np.asarray(est, float)[:, :2], np.asarray(ref, float)[:, :2]
    ma, mb = a.mean(axis=0), b.mean(axis=0)
    u, _, vt = np.linalg.svd((b - mb).T @ (a - ma))
    d = np.diag([1.0, np.sign(np.linalg.det(u @ vt))])           # no reflection
    r = u @ d @ vt
    return r, mb - r @ ma


def ate_rmse(est: np.ndarray, ref: np.ndarray) -> float:
    """Absolute trajectory error: RMSE of the positions (m) after the rigid alignment of est to ref.

    PoRA's absolute_trajectory_rmse (third_party/pora-exercises/ch14/slam_utils.py:134) aligns only the first position.
    A rigid fit over all poses does not depend on the error of one pose.
    """
    r, t = align_rigid(est, ref)
    moved = np.asarray(est, float)[:, :2] @ r.T + t
    return float(np.sqrt(np.mean(np.sum((moved - np.asarray(ref, float)[:, :2]) ** 2, axis=1))))


# ----------------------------------------------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------------------------------------------

def plot_graph(ax, graph: PoseGraph, poses: np.ndarray | None = None, title: str = "", color: str = "tab:blue",
               loops: bool = True, label: str | None = None, lw: float = 0.8) -> None:
    """Draw the trajectory of `poses` (default: the initial guess) and its loop closures.

    True loop closures are thin grey lines; false ones are red lines.
    """
    x = graph.poses if poses is None else np.asarray(poses, float)
    if loops:
        for kind, col, alpha in ((LOOP, "0.6", 0.35), (FALSE_LOOP, "tab:red", 0.7)):
            sel = graph.kind == kind
            if np.any(sel):
                segs = np.stack([x[graph.i[sel], :2], x[graph.j[sel], :2]], axis=1)
                ax.add_collection(LineCollection(segs, colors=col, linewidths=0.4, alpha=alpha, zorder=1))
    ax.plot(x[:, 0], x[:, 1], color=color, lw=lw, label=label, zorder=2)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_title(title, fontsize=9)
    ax.tick_params(labelsize=7)


def savefig(fig, path: str | os.PathLike) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
