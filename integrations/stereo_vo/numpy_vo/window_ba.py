# SPDX-License-Identifier: Apache-2.0
"""Sliding-window bundle adjustment of the NumPy stereo VO (own code), the stage SlidingWindowBA of twin_vo.

Same factors as twin_vo (src/backend/sliding_window_ba.cpp, commit 374efde):
  stereo factor   residual (uL, uR, v) - pi_stereo(R_k^T (L_j - t_k)), sigma 1 px, Huber k = 1.345   (:23-26, :79-82)
  motion factor   the PnP motion between frames k-1 and k, sigmas 0.05 rad and 0.3 m              (:28-31, :73-77)
  landmarks       created at the second stereo sighting of a track, both sightings added           (:121-134)
  gate            a known landmark must project within gate_px of a new sighting, else it retires (:85-119)
  cap             at most max_factors stereo factors per frame, old tracks first                   (:100-104)
  window          frames k - lag ... k (key time = frame index, GTSAM fixed lag 10)                (:45-46)

One deliberate difference: twin_vo marginalizes the frames that leave the window into a linear prior
(GTSAM IncrementalFixedLagSmoother). This file conditions on them instead: the oldest frame of the window is held
fixed at its current estimate, and the observations of dropped frames are removed. The solver is
Levenberg-Marquardt with the Schur complement on the landmarks (Triggs et al. 2000, section 6.1).
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np

from integrations.stereo_vo.numpy_vo.geometry import StereoCamera, hat, invert, local, retract, to_camera

MIN_DEPTH = 0.05   # m: an observation of a point closer than this (or behind) gets weight 0


def huber_weight(s: np.ndarray, k: float) -> np.ndarray:
    """IRLS weight of the Huber kernel on the whitened residual norm s: 1 inside k, k / s outside."""
    s = np.asarray(s, dtype=float)
    return np.where(s <= k, 1.0, k / np.maximum(s, 1e-12))


def huber_cost(s: np.ndarray, k: float) -> np.ndarray:
    """Huber cost: s^2 / 2 inside k, k (s - k / 2) outside."""
    s = np.asarray(s, dtype=float)
    return np.where(s <= k, 0.5 * s * s, k * (s - 0.5 * k))


class SlidingWindowBA:
    def __init__(self, cam: StereoCamera, lag: int = 10, max_factors: int = 150, gate_px: float = 5.0,
                 huber_k: float = 1.345, motion_sigmas=(0.05, 0.05, 0.05, 0.3, 0.3, 0.3), iterations: int = 5):
        self.cam, self.lag, self.max_factors, self.gate_px = cam, lag, max_factors, gate_px
        self.huber_k, self.iterations = huber_k, iterations
        self.motion_sigmas = np.asarray(motion_sigmas, float)
        self.reset(0, np.eye(4))

    def reset(self, frame: int, pose: np.ndarray) -> None:
        self.poses: OrderedDict[int, np.ndarray] = OrderedDict({frame: pose.copy()})
        self.motions: dict[int, np.ndarray] = {}
        self.landmarks: dict[int, np.ndarray] = {}
        self.obs: dict[int, dict[int, np.ndarray]] = {frame: {}}   # frame -> {landmark id: (uL, uR, v)}
        self.track_landmark: dict[int, int] = {}
        self.first_seen: dict[int, tuple[int, np.ndarray]] = {}
        self.next_landmark = 0

    # ----------------------------------------------------------------- bookkeeping, as twin_vo addFrame
    def add_frame(self, k: int, predicted: np.ndarray, motion: np.ndarray | None, ids: np.ndarray,
                  points: np.ndarray, right_u: np.ndarray, points_cam: np.ndarray) -> dict:
        """Add frame k at its predicted pose, then optimise the window. Returns the refined pose and counts."""
        out = {"stereo_factors": 0, "new_landmarks": 0, "retired_landmarks": 0}
        if k not in self.poses:
            self.poses[k] = predicted.copy()
            self.obs[k] = {}
        if motion is not None:
            self.motions[k] = motion.copy()
        obs_k = self.obs[k]
        track_landmark, first_seen = {}, {}
        for i in np.flatnonzero(np.isfinite(right_u)):
            if out["stereo_factors"] >= self.max_factors:
                break
            track = int(ids[i])
            z = np.array([points[i, 0], right_u[i], points[i, 1]])
            lid = self.track_landmark.get(track)
            if lid is not None and lid in self.landmarks:
                if self._agrees(predicted, self.landmarks[lid], z):
                    obs_k[lid] = z
                    track_landmark[track] = lid
                    out["stereo_factors"] += 1
                    continue
                out["retired_landmarks"] += 1
            first = self.first_seen.get(track)
            if first is not None and first[0] in self.poses:
                lid = self.next_landmark
                self.next_landmark += 1
                p = points_cam[i]
                self.landmarks[lid] = predicted[:3, :3] @ p + predicted[:3, 3]
                self.obs[first[0]][lid] = first[1]
                obs_k[lid] = z
                track_landmark[track] = lid
                out["stereo_factors"] += 2
                out["new_landmarks"] += 1
                continue
            first_seen[track] = (k, z)
        self.track_landmark, self.first_seen = track_landmark, first_seen
        self._slide(k)
        self._optimise()
        out["pose"] = self.poses[k].copy()
        return out

    def _agrees(self, pose: np.ndarray, landmark: np.ndarray, z: np.ndarray) -> bool:
        pc = to_camera(pose, landmark[None])[0]
        if pc[2] <= MIN_DEPTH:
            return False
        return bool(np.linalg.norm(self.cam.project_stereo(pc[None])[0] - z) <= self.gate_px)

    def _slide(self, k: int) -> None:
        """Keep frames k - lag ... k; drop older frames, their observations and landmarks nobody sees."""
        for f in [f for f in self.poses if f < k - self.lag]:
            del self.poses[f]
            del self.obs[f]
            self.motions.pop(f, None)
        seen = set()
        for o in self.obs.values():
            seen.update(o)
        for lid in [lid for lid in self.landmarks if lid not in seen]:
            del self.landmarks[lid]

    # ----------------------------------------------------------------- the solver
    def _arrays(self):
        frames = list(self.poses)
        f_index = {f: i for i, f in enumerate(frames)}
        lids = sorted(self.landmarks)
        l_index = {lid: j for j, lid in enumerate(lids)}
        fi, li, z = [], [], []
        for f, o in self.obs.items():
            for lid, zz in o.items():
                fi.append(f_index[f])
                li.append(l_index[lid])
                z.append(zz)
        return frames, lids, np.asarray(fi, int), np.asarray(li, int), np.asarray(z, float).reshape(-1, 3)

    def _stereo_terms(self, poses: np.ndarray, L: np.ndarray, fi: np.ndarray, li: np.ndarray, z: np.ndarray):
        R, t = poses[fi, :3, :3], poses[fi, :3, 3]
        pc = np.einsum("nba,nb->na", R, L[li] - t)             # R^T (L - t)
        valid = pc[:, 2] > MIN_DEPTH
        safe = np.where(valid[:, None], pc, np.array([0.0, 0.0, 1.0]))
        r = self.cam.project_stereo(safe) - z
        s = np.linalg.norm(r, axis=1)
        return pc, safe, r, s, valid

    def cost(self, poses: np.ndarray, L: np.ndarray, fi, li, z, frames) -> float:
        _, _, _, s, valid = self._stereo_terms(poses, L, fi, li, z)
        total = float(np.sum(huber_cost(s[valid], self.huber_k)))
        for a, b, e in self._motion_residuals(poses, frames):
            total += 0.5 * float(e @ e)
        return total

    def _motion_residuals(self, poses: np.ndarray, frames: list[int]):
        index = {f: i for i, f in enumerate(frames)}
        for kk, meas in self.motions.items():
            if kk in index and kk - 1 in index:
                a, b = index[kk - 1], index[kk]
                e = local(meas, invert(poses[a]) @ poses[b]) / self.motion_sigmas
                yield a, b, e

    def _optimise(self) -> None:
        frames, lids, fi, li, z = self._arrays()
        nf = len(frames) - 1              # free poses: all but the oldest
        if nf <= 0 or len(lids) == 0 and not self.motions:
            return
        poses = np.stack([self.poses[f] for f in frames])
        L = np.stack([self.landmarks[lid] for lid in lids]) if lids else np.zeros((0, 3))
        nl = len(L)
        lam = 1e-4
        cost = self.cost(poses, L, fi, li, z, frames)
        for _ in range(self.iterations):
            # --- linearise: stereo factors
            pc, safe, r, s, valid = self._stereo_terms(poses, L, fi, li, z)
            w = huber_weight(s, self.huber_k) * valid
            Jpi = self.cam.stereo_jacobian(safe)                                  # (m, 3, 3)
            Jp = np.concatenate([Jpi @ hat(pc), -Jpi], axis=2)                    # d pc/d w = [pc]x, d pc/d rho = -I
            Jl = Jpi @ poses[fi, :3, :3].transpose(0, 2, 1)                       # d pc / d L = R^T
            Hpp = np.zeros((nf, 6, nf, 6))
            Hpl = np.zeros((nf, nl, 6, 3))
            Hll = np.zeros((nl, 3, 3))
            bp = np.zeros((nf, 6))
            bl = np.zeros((nl, 3))
            free = fi - 1                                                         # pose 0 (the oldest) is fixed
            m = free >= 0
            wJp, wJl = Jp * w[:, None, None], Jl * w[:, None, None]
            np.add.at(Hll, li, np.einsum("nai,naj->nij", wJl, Jl))
            np.add.at(bl, li, np.einsum("nai,na->ni", wJl, r))
            hpp = np.einsum("nai,naj->nij", wJp[m], Jp[m])
            for i in range(nf):
                sel = free[m] == i
                Hpp[i, :, i, :] += hpp[sel].sum(0)
            Hpl[free[m], li[m]] += np.einsum("nai,naj->nij", wJp[m], Jl[m])
            np.add.at(bp, free[m], np.einsum("nai,na->ni", wJp[m], r[m]))
            # --- linearise: motion factors (numeric Jacobians, at most `lag` of them)
            for a, b, e in self._motion_residuals(poses, frames):
                Ja, Jb = self._motion_jacobians(poses, frames, a, b)
                for ia, Ji in ((a - 1, Ja), (b - 1, Jb)):
                    if ia < 0:
                        continue
                    bp[ia] += Ji.T @ e
                    for ib, Jj in ((a - 1, Ja), (b - 1, Jb)):
                        if ib >= 0:
                            Hpp[ia, :, ib, :] += Ji.T @ Jj
            Hpp = Hpp.reshape(6 * nf, 6 * nf)
            # --- Levenberg-Marquardt step with the Schur complement on the landmarks
            accepted = False
            for _ in range(6):
                dp, dl = self.solve(Hpp, Hpl, Hll, bp, bl, lam)
                new_poses = poses.copy()
                for i in range(nf):
                    new_poses[i + 1] = retract(poses[i + 1], dp[i])
                new_L = L + dl
                new_cost = self.cost(new_poses, new_L, fi, li, z, frames)
                if new_cost < cost:
                    poses, L, cost, lam, accepted = new_poses, new_L, new_cost, max(lam / 10.0, 1e-9), True
                    break
                lam *= 10.0
            if not accepted or np.abs(dp).max(initial=0.0) < 1e-9:
                break
        for f, T in zip(frames, poses):
            self.poses[f] = T
        for lid, p in zip(lids, L):
            self.landmarks[lid] = p

    def _motion_jacobians(self, poses, frames, a, b, h=1e-6):
        def err(Ta, Tb):
            return local(self.motions[frames[b]], invert(Ta) @ Tb) / self.motion_sigmas
        Ja, Jb = np.zeros((6, 6)), np.zeros((6, 6))
        for j in range(6):
            d = np.zeros(6)
            d[j] = h
            Ja[:, j] = (err(retract(poses[a], d), poses[b]) - err(retract(poses[a], -d), poses[b])) / (2 * h)
            Jb[:, j] = (err(poses[a], retract(poses[b], d)) - err(poses[a], retract(poses[b], -d))) / (2 * h)
        return Ja, Jb

    @staticmethod
    def solve(Hpp, Hpl, Hll, bp, bl, lam):
        """Solve (H + lam diag H) dx = -b. The landmark block is block diagonal, so eliminate it first:
        S = Hpp - Hpl Hll^-1 Hlp, g = bp - Hpl Hll^-1 bl, S dp = -g, then dl = Hll^-1 (-bl - Hlp dp)."""
        nf, nl = Hpl.shape[0], Hpl.shape[1]
        A = Hpp + lam * np.diag(np.diag(Hpp) + 1e-9)
        D = Hll + lam * (np.einsum("nii->ni", Hll)[:, :, None] * np.eye(3) + 1e-9 * np.eye(3))
        Dinv = np.linalg.inv(D)                                                  # one 3 x 3 inverse per landmark
        Y = np.einsum("pnij,njk->pnik", Hpl, Dinv)                              # Hpl Hll^-1, block by block
        Yf = Y.transpose(0, 2, 1, 3).reshape(6 * nf, 3 * nl)
        Hf = Hpl.transpose(0, 2, 1, 3).reshape(6 * nf, 3 * nl)
        S = A - Yf @ Hf.T
        g = bp.reshape(-1) - Yf @ bl.reshape(-1)
        dp = np.linalg.solve(S, -g)
        rhs = -bl - np.einsum("pnij,pi->nj", Hpl, dp.reshape(nf, 6))
        dl = np.einsum("nij,nj->ni", Dinv, rhs)
        return dp.reshape(nf, 6), dl
