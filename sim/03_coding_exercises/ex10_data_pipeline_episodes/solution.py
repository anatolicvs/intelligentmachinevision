"""
Interview coding exercise 10: robot data pipeline engineering (reference solution).

Mirrors, in numpy-only form, the storage/processing layer of hw3's teleop
pipeline: `ZarrEpisodeWriter` (raw capture, `hw3/teleop_utils.py`),
`compute_actions.py` (delta actions per action space), and `hw3/dataset.py`
(loading + merging). See README.md for the full interview framing.

Dependencies: python stdlib + numpy only (torch is permitted but unused here
-- nothing in this exercise needs autograd or GPU tensors).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

# --------------------------------------------------------------------------- #
# Schema
# --------------------------------------------------------------------------- #
# Per-step shape (excluding the leading time axis) and dtype for every array
# an episode must carry. `state_ee_xyz`, `state_gripper`, `state_cube`,
# `state_obstacle`, `timestamps`, and `camera_frame_ids` are the six fields
# named in the spec; `state_ee_quat` and `state_joints` are added so that all
# three action spaces below (`ee_xyz`, `joints`, `full_ee`) have a state to
# read from -- exactly mirroring hw3's `state_ee` (pos+quat) and
# `state_joints` (6-dim, Jaw excluded for the `joints` action space).
SCHEMA: Dict[str, Tuple[Tuple[int, ...], np.dtype]] = {
    "state_ee_xyz": ((3,), np.dtype(np.float32)),
    "state_ee_quat": ((4,), np.dtype(np.float32)),  # wxyz, unit quaternion
    "state_joints": ((5,), np.dtype(np.float32)),
    "state_gripper": ((1,), np.dtype(np.float32)),
    "state_cube": ((7,), np.dtype(np.float32)),  # pos(3) + quat_wxyz(4)
    "state_obstacle": ((3,), np.dtype(np.float32)),
    "timestamps": ((), np.dtype(np.float64)),
    "camera_frame_ids": ((), np.dtype(np.int64)),
}
ALL_KEYS: Tuple[str, ...] = tuple(SCHEMA)
STATE_KEYS: Tuple[str, ...] = (
    "state_ee_xyz",
    "state_ee_quat",
    "state_joints",
    "state_gripper",
    "state_cube",
    "state_obstacle",
)
ACTION_SPACES: Tuple[str, ...] = ("ee_xyz", "joints", "full_ee")


def _full_shape(key: str, length: int) -> Tuple[int, ...]:
    per_step_shape, _dtype = SCHEMA[key]
    return (length,) + per_step_shape


def _empty_arrays() -> Dict[str, np.ndarray]:
    return {k: np.empty(_full_shape(k, 0), dtype=dt) for k, (_shape, dt) in SCHEMA.items()}


# --------------------------------------------------------------------------- #
# Schema validation
# --------------------------------------------------------------------------- #
def validate_episode_schema(episode: Dict[str, np.ndarray]) -> int:
    """Validate a single episode's dict-of-arrays against ``SCHEMA``.

    Checks (in order, raising ``ValueError`` on the first violation found):
      1. The key set matches ``ALL_KEYS`` exactly (no missing, no extra keys).
      2. Every array's leading dimension (time axis) is the same length L.
      3. Every array's trailing shape matches ``SCHEMA[key][0]``.
      4. Every array's dtype matches ``SCHEMA[key][1]``'s kind (floating
         arrays must be floating-point, integer arrays must be integer) --
         this catches e.g. accidentally passing float64 gripper commands or
         float ids without being needlessly strict about exact bit-width.
      5. ``timestamps`` is strictly monotonically increasing (no repeated or
         out-of-order timestamps -- a corrupted or shuffled capture stream
         is exactly the failure mode this guards against).

    Args:
        episode: dict mapping every key in ``ALL_KEYS`` to a numpy array of
            shape ``(L,) + SCHEMA[key][0]``.

    Returns:
        The validated episode length L (>= 1).

    Raises:
        ValueError: on any schema violation described above.
    """
    got_keys = set(episode)
    want_keys = set(ALL_KEYS)
    if got_keys != want_keys:
        missing = want_keys - got_keys
        extra = got_keys - want_keys
        raise ValueError(
            f"Episode key set mismatch: missing={sorted(missing)}, "
            f"extra={sorted(extra)}"
        )

    lengths = {k: episode[k].shape[0] for k in ALL_KEYS}
    L = lengths["timestamps"]
    if L < 1:
        raise ValueError("Episode must have at least 1 step.")
    for k, n in lengths.items():
        if n != L:
            raise ValueError(
                f"Inconsistent episode length: 'timestamps' has {L} steps "
                f"but '{k}' has {n}."
            )

    for key, (per_step_shape, dtype) in SCHEMA.items():
        arr = episode[key]
        expected_shape = (L,) + per_step_shape
        if arr.shape != expected_shape:
            raise ValueError(
                f"'{key}' has shape {arr.shape}, expected {expected_shape}."
            )
        want_floating = np.issubdtype(dtype, np.floating)
        got_floating = np.issubdtype(arr.dtype, np.floating)
        if want_floating != got_floating:
            raise ValueError(
                f"'{key}' has dtype {arr.dtype}, expected a "
                f"{'floating-point' if want_floating else 'integer'} dtype."
            )

    ts = episode["timestamps"]
    if L > 1 and not np.all(np.diff(ts) > 0):
        raise ValueError("'timestamps' must be strictly monotonically increasing.")

    return L


# --------------------------------------------------------------------------- #
# EpisodeStore: flat concatenated arrays + episode_ends (zarr-style layout)
# --------------------------------------------------------------------------- #
@dataclass
class EpisodeStore:
    """Append-only store of variable-length episodes as flat concatenated arrays.

    Layout (mirrors zarr's `data/<key>` + `meta/episode_ends` convention used
    by `hw3.teleop_utils.ZarrEpisodeWriter`): every array in ``self.data`` has
    shape ``(N,) + SCHEMA[key][0]`` where N is the *total* number of steps
    across *all* episodes concatenated along axis 0 -- there is no per-episode
    nesting. Episode boundaries are recovered from ``episode_ends``, a
    strictly increasing ``(M,)`` int64 array of cumulative end indices: episode
    i occupies the half-open flat range ``[episode_ends[i-1], episode_ends[i])``
    (with ``episode_ends[-1] == 0`` implicit for i=0).

    This layout (rather than one array-of-arrays per episode) is what lets a
    dataset be stored as a handful of large, chunked, compressible arrays --
    the same reason zarr datasets in hw3 are laid out this way -- and it is
    what every function in this module (`compute_actions`, `filter_idle_segments`,
    `resample_to_rate`, `merge_stores`) operates on. See README "Why store
    flat arrays plus episode_ends" for the full systems argument.
    """

    data: Dict[str, np.ndarray] = field(default_factory=_empty_arrays)
    episode_ends: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=np.int64))

    # -- construction -------------------------------------------------- #
    @classmethod
    def from_arrays(cls, data: Dict[str, np.ndarray], episode_ends: np.ndarray) -> "EpisodeStore":
        """Build a store directly from already-concatenated arrays (no re-validation
        of individual episodes -- used internally by filter/resample/merge, which
        construct arrays that are known-consistent by construction)."""
        ep_ends = np.asarray(episode_ends, dtype=np.int64)
        cleaned = {k: np.asarray(data[k], dtype=SCHEMA[k][1]) for k in ALL_KEYS}
        n = cleaned["timestamps"].shape[0]
        if ep_ends.size > 0 and int(ep_ends[-1]) != n:
            raise ValueError(
                f"episode_ends[-1]={int(ep_ends[-1])} does not match total step "
                f"count {n}."
            )
        return cls(data=cleaned, episode_ends=ep_ends)

    # -- writing --------------------------------------------------------- #
    def append_episode(self, episode: Dict[str, np.ndarray]) -> None:
        """Validate and append one episode's worth of steps.

        Args:
            episode: dict-of-arrays for a single episode, keyed by every name
                in ``ALL_KEYS``, each of shape ``(L,) + SCHEMA[key][0]``. L can
                differ between calls (variable-length episodes).

        Raises:
            ValueError: if ``episode`` fails :func:`validate_episode_schema`.

        After a successful call, ``self.data[key]`` grows by L along axis 0
        for every key, and a new cumulative boundary
        ``old_total + L`` is appended to ``self.episode_ends``.
        """
        L = validate_episode_schema(episode)
        for key, (_shape, dtype) in SCHEMA.items():
            arr = np.asarray(episode[key], dtype=dtype)
            self.data[key] = np.concatenate([self.data[key], arr], axis=0)
        prev_total = int(self.episode_ends[-1]) if self.episode_ends.size > 0 else 0
        self.episode_ends = np.append(self.episode_ends, prev_total + L).astype(np.int64)

    # -- read-only accessors ---------------------------------------------- #
    def num_episodes(self) -> int:
        return int(self.episode_ends.shape[0])

    def num_steps(self) -> int:
        return int(self.data["timestamps"].shape[0])

    def episode_ranges(self) -> List[Tuple[int, int]]:
        """Return ``[(start_0, end_0), (start_1, end_1), ...]`` flat index pairs,
        one per episode, half-open ``[start, end)``."""
        if self.episode_ends.size == 0:
            return []
        starts = np.concatenate(([0], self.episode_ends[:-1]))
        return list(zip(starts.tolist(), self.episode_ends.tolist()))

    def get_episode(self, idx: int) -> Dict[str, np.ndarray]:
        """Return episode ``idx`` as a dict-of-arrays (a view/slice of ``self.data``)."""
        start, end = self.episode_ranges()[idx]
        return {k: self.data[k][start:end] for k in ALL_KEYS}

    # -- persistence -------------------------------------------------- #
    def save(self, path: Path) -> None:
        """Save via ``np.savez`` (uncompressed .npz; every SCHEMA array plus
        ``episode_ends``)."""
        payload = {k: self.data[k] for k in ALL_KEYS}
        payload["episode_ends"] = self.episode_ends
        np.savez(str(path), **payload)

    @classmethod
    def load(cls, path: Path) -> "EpisodeStore":
        with np.load(str(path)) as npz:
            data = {k: npz[k] for k in ALL_KEYS}
            episode_ends = npz["episode_ends"]
            return cls.from_arrays(data, episode_ends)

    # -- versioning ------------------------------------------------------ #
    def manifest_hash(self) -> str:
        """Content hash (sha256 hex digest) over ``episode_ends`` and every
        data array's dtype, shape, and raw bytes, in a fixed key order. Two
        stores with identical content (regardless of how they were built)
        hash identically; any change to any array or to episode boundaries
        changes the hash. Used as a lightweight dataset-version fingerprint
        (see README "manifest" discussion)."""
        h = hashlib.sha256()
        h.update(b"episode_ends")
        h.update(self.episode_ends.tobytes())
        for key in ALL_KEYS:  # ALL_KEYS is a fixed tuple -> deterministic order
            arr = self.data[key]
            h.update(key.encode("utf-8"))
            h.update(str(arr.dtype).encode("utf-8"))
            h.update(str(arr.shape).encode("utf-8"))
            h.update(np.ascontiguousarray(arr).tobytes())
        return h.hexdigest()


def _episode_hash(episode: Dict[str, np.ndarray]) -> str:
    """Content hash of a single episode's arrays (used by merge_stores for dedup)."""
    h = hashlib.sha256()
    for key in ALL_KEYS:
        arr = episode[key]
        h.update(key.encode("utf-8"))
        h.update(str(arr.dtype).encode("utf-8"))
        h.update(str(arr.shape).encode("utf-8"))
        h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# Quaternion helpers (wxyz convention), used by compute_actions("full_ee")
# --------------------------------------------------------------------------- #
def quat_conjugate(q: np.ndarray) -> np.ndarray:
    """Conjugate of unit quaternion(s) in wxyz format (= inverse for unit quats)."""
    return np.stack([q[..., 0], -q[..., 1], -q[..., 2], -q[..., 3]], axis=-1)


def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of two quaternion arrays in wxyz format."""
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    )


def quat_to_euler(q: np.ndarray) -> np.ndarray:
    """Convert wxyz quaternion(s) to Euler angles (roll, pitch, yaw), radians."""
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)
    sinp = np.clip(2.0 * (w * y - z * x), -1.0, 1.0)
    pitch = np.arcsin(sinp)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)
    return np.stack([roll, pitch, yaw], axis=-1)


# --------------------------------------------------------------------------- #
# compute_actions
# --------------------------------------------------------------------------- #
def compute_actions(store: EpisodeStore, action_space: str) -> Dict[str, np.ndarray]:
    """Compute delta actions from consecutive states, per episode, with no
    cross-episode leakage.

    For every episode of length L (occupying flat range [start, end)):
      - If L < 2 the episode contributes nothing (no transition exists) and
        is skipped entirely -- this is the explicit, documented handling of
        degenerate episodes (mirrors hw3's `compute_actions_for_episodes`).
      - Otherwise L-1 transitions are kept, indexed by t in [0, L-2]:
            state[t]  = raw_state at flat index (start + t)
            action[t] = raw_state[t+1] - raw_state[t]     (for "ee_xyz"/"joints")
        The **last step of the episode (t = L-1) is dropped**: it has no
        successor state inside this episode, so no action can be computed for
        it, and the delta is *never* taken across the episode boundary into
        the next episode's first state -- that would be a cross-episode leak.
      - "full_ee" additionally reads `state_ee_quat` and computes the delta
        rotation as Euler angles from the *relative* quaternion
        `q_rel = q_next * conj(q_curr)` (not a naive quaternion subtraction,
        which is not a valid rotation delta).
      - `action_gripper` is the **absolute** next gripper reading
        `state_gripper[t+1]` (not a delta) -- this mirrors hw3's
        `action_gripper`, which stores the *commanded* jaw target rather than
        a delta, because grippers are naturally driven by an absolute
        setpoint. Since this synthetic store does not separately log a raw
        control command, `state_gripper[t+1]` (the next *achieved* value) is
        used as a documented proxy for it.

    Args:
        store: an EpisodeStore.
        action_space: one of ``ACTION_SPACES`` = ("ee_xyz", "joints", "full_ee").
            "ee_xyz": 3-dim position delta from `state_ee_xyz`.
            "joints": 5-dim joint-angle delta from `state_joints`.
            "full_ee": 6-dim [delta_pos(3), delta_euler(3)] from
                `state_ee_xyz` + `state_ee_quat`.

    Returns:
        dict with:
          "states":       (N', D) states with the last step of each episode
                           removed (D = 3, 5, or 7 depending on action_space;
                           for "full_ee", D=7 is [pos(3), quat_wxyz(4)]).
          "actions":      (N', D_action) delta actions (D_action = 3, 5, or 6).
          "action_gripper": (N', 1) absolute next gripper targets.
          "episode_ends": (M',) cumulative end indices in the trimmed frame
                           (M' <= original M; episodes with L < 2 dropped).
          "keep_idx":     (N',) original flat indices of the kept states t
                           (i.e. NOT t+1), for aligning other auxiliary arrays.

    Raises:
        ValueError: if ``action_space`` is not one of ``ACTION_SPACES``.
    """
    if action_space not in ACTION_SPACES:
        raise ValueError(f"Unknown action_space {action_space!r}, expected one of {ACTION_SPACES}.")

    out_states: List[np.ndarray] = []
    out_actions: List[np.ndarray] = []
    out_grip: List[np.ndarray] = []
    out_ends: List[int] = []
    keep_idx_parts: List[np.ndarray] = []
    running = 0

    for start, end in store.episode_ranges():
        L = end - start
        if L < 2:
            continue  # degenerate episode: no transition available, skip entirely

        if action_space == "full_ee":
            pos = store.data["state_ee_xyz"][start:end]
            quat = store.data["state_ee_quat"][start:end]
            pos_delta = pos[1:] - pos[:-1]
            q_rel = quat_multiply(quat[1:], quat_conjugate(quat[:-1]))
            euler_delta = quat_to_euler(q_rel)
            actions = np.concatenate([pos_delta, euler_delta], axis=-1)
            states = np.concatenate([pos[:-1], quat[:-1]], axis=-1)
        else:
            key = "state_ee_xyz" if action_space == "ee_xyz" else "state_joints"
            seg = store.data[key][start:end]
            states = seg[:-1]
            actions = seg[1:] - seg[:-1]

        grip_next = store.data["state_gripper"][start + 1 : end]

        out_states.append(states)
        out_actions.append(actions)
        out_grip.append(grip_next)
        keep_idx_parts.append(np.arange(start, end - 1, dtype=np.int64))
        running += L - 1
        out_ends.append(running)

    if out_states:
        states_arr = np.concatenate(out_states, axis=0)
        actions_arr = np.concatenate(out_actions, axis=0)
        grip_arr = np.concatenate(out_grip, axis=0)
        keep_idx = np.concatenate(keep_idx_parts, axis=0)
    else:
        d_state = 7 if action_space == "full_ee" else SCHEMA[
            "state_ee_xyz" if action_space == "ee_xyz" else "state_joints"
        ][0][0]
        d_action = 6 if action_space == "full_ee" else d_state
        states_arr = np.empty((0, d_state), dtype=np.float32)
        actions_arr = np.empty((0, d_action), dtype=np.float32)
        grip_arr = np.empty((0, 1), dtype=np.float32)
        keep_idx = np.empty((0,), dtype=np.int64)

    return {
        "states": states_arr,
        "actions": actions_arr,
        "action_gripper": grip_arr,
        "episode_ends": np.array(out_ends, dtype=np.int64),
        "keep_idx": keep_idx,
    }


# --------------------------------------------------------------------------- #
# filter_idle_segments
# --------------------------------------------------------------------------- #
def filter_idle_segments(
    store: EpisodeStore, velocity_threshold: float, min_idle_len: int
) -> EpisodeStore:
    """Remove long standing-still stretches from every episode, preserving
    episode boundaries (the number of episodes never changes) and correctly
    updating ``episode_ends``.

    Per-episode algorithm:
      1. Compute the EE-xyz step velocity ``vel[t] = ||ee[t+1] - ee[t]||``
         for t in [0, L-2] (one value per *transition*, not per step).
      2. A transition t is "idle" if ``vel[t] < velocity_threshold``.
      3. Find maximal runs of consecutive idle transitions. A run spanning
         transitions [a, b) (i.e. points a, a+1, ..., b are all mutually
         near-stationary) has "idle length" ``b - a`` transitions.
      4. If a run's length is >= ``min_idle_len``, collapse it: keep point
         a (the run's first point) and point b (the run's last point, which
         is also where motion resumes), and drop the redundant interior
         points a+1, ..., b-1. Runs shorter than ``min_idle_len`` are left
         untouched (a `min_idle_len` this course teaches as "camera dwell,
         not idle" should not be stripped).
      5. Episodes with fewer than 2 steps are left untouched (no transitions
         to evaluate).

    This never removes a run's first or last point, so it can never delete
    an entire episode down to 0 steps, and it never merges or reorders
    episodes -- only interior, within-episode points are ever dropped.

    Args:
        store: an EpisodeStore.
        velocity_threshold: EE speed (units per timestamp-unit) below which a
            transition counts as idle.
        min_idle_len: minimum number of consecutive idle transitions required
            before a stretch is collapsed.

    Returns:
        A new EpisodeStore with idle interior points removed and
        ``episode_ends`` recomputed to reflect the new (possibly shorter)
        per-episode lengths. ``num_episodes()`` is unchanged.
    """
    n_total = store.num_steps()
    keep_mask = np.ones(n_total, dtype=bool)

    for start, end in store.episode_ranges():
        L = end - start
        if L < 2:
            continue
        pos = store.data["state_ee_xyz"][start:end]
        vel = np.linalg.norm(pos[1:] - pos[:-1], axis=1)  # (L-1,)
        idle = vel < velocity_threshold

        i = 0
        n_transitions = idle.shape[0]
        while i < n_transitions:
            if not idle[i]:
                i += 1
                continue
            j = i
            while j < n_transitions and idle[j]:
                j += 1
            run_len = j - i  # transitions [i, j) idle -> points i..j inclusive stationary
            if run_len >= min_idle_len:
                a = start + i
                b = start + j
                if b - a >= 2:
                    keep_mask[a + 1 : b] = False
            i = j

    new_data = {k: store.data[k][keep_mask] for k in ALL_KEYS}
    new_ends: List[int] = []
    running = 0
    for start, end in store.episode_ranges():
        running += int(keep_mask[start:end].sum())
        new_ends.append(running)

    return EpisodeStore.from_arrays(new_data, np.array(new_ends, dtype=np.int64))


# --------------------------------------------------------------------------- #
# resample_to_rate
# --------------------------------------------------------------------------- #
def resample_to_rate(store: EpisodeStore, hz: float) -> EpisodeStore:
    """Resample every episode to a fixed control rate via timestamp-based
    interpolation, independently per episode (never interpolating across an
    episode boundary).

    Per episode with original timestamps ``t[0], ..., t[L-1]`` (strictly
    increasing, possibly irregular):
      - New sample times are ``t[0], t[0] + 1/hz, t[0] + 2/hz, ...`` up to
        (but not exceeding) ``t[-1]``, with ``t[-1]`` itself appended/snapped
        as the final sample -- this guarantees both endpoints of the episode
        are preserved exactly, even when ``(t[-1]-t[0])`` is not an exact
        multiple of ``1/hz``.
      - Continuous float fields (`state_ee_xyz`, `state_ee_quat`,
        `state_joints`, `state_gripper`, `state_cube`, `state_obstacle`) are
        linearly interpolated per-dimension against the original timestamps
        (`np.interp`).
      - `camera_frame_ids` is a discrete id, not a continuous signal, so it
        is resampled by nearest-neighbor lookup against the original
        timestamps instead of interpolated (interpolating a frame id would
        produce a nonsensical fractional id).
      - Episodes with L < 2 are copied through unchanged (nothing to
        interpolate against).

    Args:
        store: an EpisodeStore.
        hz: target sampling rate in Hz (samples per unit of `timestamps`,
            which is assumed to be in seconds, matching hw3's `control_hz`).

    Returns:
        A new EpisodeStore with resampled data and recomputed `episode_ends`.
    """
    if hz <= 0:
        raise ValueError(f"hz must be positive, got {hz}.")
    dt = 1.0 / hz

    new_data: Dict[str, List[np.ndarray]] = {k: [] for k in ALL_KEYS}
    new_ends: List[int] = []
    running = 0

    for start, end in store.episode_ranges():
        L = end - start
        if L < 2:
            for k in ALL_KEYS:
                new_data[k].append(store.data[k][start:end])
            running += L
            new_ends.append(running)
            continue

        t = store.data["timestamps"][start:end].astype(np.float64)
        t0, t1 = float(t[0]), float(t[-1])
        n_steps = int(np.floor((t1 - t0) / dt + 1e-9))
        new_t = t0 + dt * np.arange(n_steps + 1)
        if new_t[-1] < t1 - 1e-9:
            new_t = np.append(new_t, t1)
        else:
            new_t[-1] = t1  # snap exactly onto the endpoint

        # nearest-neighbor lookup indices for discrete fields
        right_idx = np.clip(np.searchsorted(t, new_t, side="left"), 0, L - 1)
        left_idx = np.clip(right_idx - 1, 0, L - 1)
        use_left = np.abs(t[left_idx] - new_t) <= np.abs(t[right_idx] - new_t)
        nearest_idx = np.where(use_left, left_idx, right_idx)

        for key in ALL_KEYS:
            arr = store.data[key][start:end]
            per_step_shape, dtype = SCHEMA[key]
            if key == "timestamps":
                resampled = new_t.astype(dtype)
            elif key == "camera_frame_ids":
                resampled = arr[nearest_idx].astype(dtype)
            elif per_step_shape == ():
                resampled = np.interp(new_t, t, arr).astype(dtype)
            else:
                cols = [np.interp(new_t, t, arr[:, d]) for d in range(arr.shape[1])]
                resampled = np.stack(cols, axis=1).astype(dtype)
            new_data[key].append(resampled)

        running += new_t.shape[0]
        new_ends.append(running)

    final_data = {
        k: (np.concatenate(v, axis=0) if v else np.empty(_full_shape(k, 0), dtype=SCHEMA[k][1]))
        for k, v in new_data.items()
    }
    return EpisodeStore.from_arrays(final_data, np.array(new_ends, dtype=np.int64))


# --------------------------------------------------------------------------- #
# merge_stores
# --------------------------------------------------------------------------- #
def merge_stores(stores: List[EpisodeStore]) -> EpisodeStore:
    """Concatenate multiple EpisodeStores into one, de-duplicating episodes by
    content hash.

    Episodes are visited in the order the stores/episodes are given; an
    episode whose content hash (see :func:`_episode_hash` -- same idea as
    :meth:`EpisodeStore.manifest_hash` but scoped to one episode) has already
    been seen is skipped (its data is byte-identical to an episode already
    kept, so keeping it again would only inflate storage and double-count it
    in downstream statistics/training -- this happens in practice when the
    same DAgger takeover or the same raw teleop recording is accidentally
    re-ingested from two directories).

    Args:
        stores: list of EpisodeStore instances to merge (e.g. multiple
            teleop sessions, or teleop + DAgger stores, mirroring hw3's
            `load_and_merge_zarrs` which merges every `.zarr` found under a
            directory).

    Returns:
        A new EpisodeStore containing every distinct episode across all
        input stores, in encounter order, with freshly computed
        `episode_ends`.
    """
    seen: set = set()
    new_data: Dict[str, List[np.ndarray]] = {k: [] for k in ALL_KEYS}
    new_ends: List[int] = []
    running = 0

    for store in stores:
        for start, end in store.episode_ranges():
            episode = {k: store.data[k][start:end] for k in ALL_KEYS}
            h = _episode_hash(episode)
            if h in seen:
                continue
            seen.add(h)
            for k in ALL_KEYS:
                new_data[k].append(episode[k])
            running += end - start
            new_ends.append(running)

    final_data = {
        k: (np.concatenate(v, axis=0) if v else np.empty(_full_shape(k, 0), dtype=SCHEMA[k][1]))
        for k, v in new_data.items()
    }
    return EpisodeStore.from_arrays(final_data, np.array(new_ends, dtype=np.int64))


# --------------------------------------------------------------------------- #
# Dataset statistics report
# --------------------------------------------------------------------------- #
def dataset_statistics(store: EpisodeStore, velocity_threshold: float = 1e-3) -> Dict[str, Any]:
    """Compute a summary report of the dataset held by ``store``.

    Args:
        store: an EpisodeStore.
        velocity_threshold: EE speed below which a transition counts as
            idle, for the reported `idle_fraction` (same semantics as
            :func:`filter_idle_segments`'s `velocity_threshold`).

    Returns:
        dict with:
          "num_episodes": int
          "num_steps": int
          "total_duration_s": float, sum over episodes of
              `timestamps[end-1] - timestamps[start]`.
          "mean_episode_duration_s": float (0.0 if no episodes).
          "per_key_mean": {state_key: (D,) or scalar np.ndarray of the
              feature-wise mean across all steps in all episodes}, for every
              key in STATE_KEYS.
          "per_key_std": same shape, feature-wise std.
          "idle_fraction": float in [0, 1], fraction of all transitions
              (across all episodes with >= 2 steps) whose EE-xyz velocity is
              below `velocity_threshold`.
    """
    ranges = store.episode_ranges()
    n_episodes = store.num_episodes()
    n_steps = store.num_steps()

    durations = []
    for start, end in ranges:
        if end > start:
            durations.append(
                float(store.data["timestamps"][end - 1] - store.data["timestamps"][start])
            )
        else:
            durations.append(0.0)

    per_key_mean: Dict[str, Any] = {}
    per_key_std: Dict[str, Any] = {}
    for key in STATE_KEYS:
        arr = store.data[key]
        if arr.shape[0] == 0:
            per_key_mean[key] = None
            per_key_std[key] = None
        else:
            per_key_mean[key] = arr.mean(axis=0)
            per_key_std[key] = arr.std(axis=0)

    idle_count = 0
    total_transitions = 0
    for start, end in ranges:
        L = end - start
        if L < 2:
            continue
        pos = store.data["state_ee_xyz"][start:end]
        vel = np.linalg.norm(pos[1:] - pos[:-1], axis=1)
        idle_count += int((vel < velocity_threshold).sum())
        total_transitions += vel.shape[0]
    idle_fraction = float(idle_count / total_transitions) if total_transitions > 0 else 0.0

    return {
        "num_episodes": n_episodes,
        "num_steps": n_steps,
        "total_duration_s": float(sum(durations)),
        "mean_episode_duration_s": float(np.mean(durations)) if durations else 0.0,
        "per_key_mean": per_key_mean,
        "per_key_std": per_key_std,
        "idle_fraction": idle_fraction,
    }
