"""EKF-SLAM: one Gaussian over the robot pose and every landmark position.

State vector: [x, y, heading, l0x, l0y, l1x, l1y, ...]. The covariance keeps
the correlations between the robot and the landmarks, which is what lets a
loop closure pull the whole map back into shape.
"""
from __future__ import annotations

from typing import Dict, Hashable, Iterable, List, Optional, Tuple

import numpy as np

from .models import (
    inverse_measure,
    inverse_measure_jacobians,
    measure,
    measure_jacobians,
    motion,
    motion_jacobians,
    wrap_angle,
)

# Chi-square quantiles, 2 degrees of freedom.
GATE_ASSOCIATE = 9.21   # 99%: accept a match below this
GATE_NEW = 25.0         # start a new landmark above this; in between is ambiguous


class EKFSLAM:
    def __init__(self, pose, sigma_v, sigma_w, sigma_r, sigma_phi, pose_cov=None):
        self.mu = np.array(pose, dtype=float)
        if self.mu.shape != (3,):
            raise ValueError("pose must be (x, y, heading)")
        self.P = np.zeros((3, 3)) if pose_cov is None else np.array(pose_cov, dtype=float)
        if self.P.shape != (3, 3):
            raise ValueError("pose_cov must be 3x3")
        self.M = np.diag([sigma_v ** 2, sigma_w ** 2])      # control noise
        self.R = np.diag([sigma_r ** 2, sigma_phi ** 2])    # measurement noise
        self._slots: Dict[Hashable, int] = {}

    # ---- views ----------------------------------------------------------
    @property
    def n_landmarks(self) -> int:
        return (len(self.mu) - 3) // 2

    @property
    def pose(self) -> np.ndarray:
        return self.mu[:3].copy()

    @property
    def pose_cov(self) -> np.ndarray:
        return self.P[:3, :3].copy()

    def landmark(self, slot: int) -> np.ndarray:
        i = self._offset(slot)
        return self.mu[i:i + 2].copy()

    def landmark_cov(self, slot: int) -> np.ndarray:
        i = self._offset(slot)
        return self.P[i:i + 2, i:i + 2].copy()

    def landmarks(self) -> np.ndarray:
        return self.mu[3:].reshape(-1, 2).copy()

    def slot_of(self, landmark_id: Hashable) -> Optional[int]:
        return self._slots.get(landmark_id)

    def _offset(self, slot: int) -> int:
        if not 0 <= slot < self.n_landmarks:
            raise IndexError("no landmark in slot %r" % (slot,))
        return 3 + 2 * slot

    # ---- predict --------------------------------------------------------
    def predict(self, v: float, w: float, dt: float) -> None:
        """Move the robot. Landmarks are static, so only the robot rows change."""
        F, V = motion_jacobians(self.mu[:3], v, w, dt)
        self.mu[:3] = motion(self.mu[:3], v, w, dt)
        self.P[:3, :3] = F @ self.P[:3, :3] @ F.T + V @ self.M @ V.T
        cross = F @ self.P[:3, 3:]
        self.P[:3, 3:] = cross
        self.P[3:, :3] = cross.T

    # ---- update ---------------------------------------------------------
    def _innovation(self, z, slot: int):
        i = self._offset(slot)
        lm = self.mu[i:i + 2]
        z_hat = measure(self.mu[:3], lm)
        Hr, Hl = measure_jacobians(self.mu[:3], lm)
        H = np.zeros((2, len(self.mu)))
        H[:, :3] = Hr
        H[:, i:i + 2] = Hl
        nu = np.array([z[0] - z_hat[0], float(wrap_angle(z[1] - z_hat[1]))])
        S = H @ self.P @ H.T + self.R
        return nu, S, H

    def mahalanobis(self, z, slot: int) -> float:
        """Squared Mahalanobis distance between a measurement and a landmark."""
        nu, S, _ = self._innovation(z, slot)
        return float(nu @ np.linalg.solve(S, nu))

    def mahalanobis_all(self, z) -> np.ndarray:
        """mahalanobis(z, slot) for every landmark at once (vectorised)."""
        n = self.n_landmarks
        if n == 0:
            return np.empty(0)
        pose = self.mu[:3]
        lms = self.mu[3:].reshape(n, 2)
        dx = lms[:, 0] - pose[0]
        dy = lms[:, 1] - pose[1]
        q = np.maximum(dx * dx + dy * dy, 1e-12)
        r = np.sqrt(q)
        Hr = np.zeros((n, 2, 3))
        Hr[:, 0, 0], Hr[:, 0, 1] = -dx / r, -dy / r
        Hr[:, 1, 0], Hr[:, 1, 1], Hr[:, 1, 2] = dy / q, -dx / q, -1.0
        Hl = np.zeros((n, 2, 2))
        Hl[:, 0, 0], Hl[:, 0, 1] = dx / r, dy / r
        Hl[:, 1, 0], Hl[:, 1, 1] = -dy / q, dx / q
        idx = np.arange(n)
        P_rl = self.P[:3, 3:].reshape(3, n, 2).transpose(1, 0, 2)        # (n, 3, 2)
        P_ll = self.P[3:, 3:].reshape(n, 2, n, 2)[idx, :, idx, :]        # (n, 2, 2)
        HrT, HlT = Hr.transpose(0, 2, 1), Hl.transpose(0, 2, 1)
        cross = Hr @ P_rl @ HlT
        S = Hr @ self.P[:3, :3] @ HrT + cross + cross.transpose(0, 2, 1) + Hl @ P_ll @ HlT + self.R
        nu = np.stack([z[0] - r, wrap_angle(z[1] - (np.arctan2(dy, dx) - pose[2]))], axis=1)
        solved = np.linalg.solve(S, nu[:, :, None])[:, :, 0]
        return np.einsum("ij,ij->i", nu, solved)

    def update(self, z, slot: int) -> None:
        """Fuse one (range, bearing) measurement of a known landmark."""
        nu, S, H = self._innovation(z, slot)
        K = np.linalg.solve(S, H @ self.P).T          # P H^T S^-1, S symmetric
        self.mu = self.mu + K @ nu
        self.mu[2] = float(wrap_angle(self.mu[2]))
        # Joseph form: stays symmetric and positive semi-definite under rounding.
        A = np.eye(len(self.mu)) - K @ H
        self.P = A @ self.P @ A.T + K @ self.R @ K.T
        self.P = 0.5 * (self.P + self.P.T)

    def add_landmark(self, z) -> int:
        """Append a landmark first seen at (range, bearing). Returns its slot."""
        pose = self.mu[:3]
        Gr, Gz = inverse_measure_jacobians(pose, z)
        n = len(self.mu)
        P = np.zeros((n + 2, n + 2))
        P[:n, :n] = self.P
        cross = Gr @ self.P[:3, :]
        P[n:, :n] = cross
        P[:n, n:] = cross.T
        P[n:, n:] = Gr @ self.P[:3, :3] @ Gr.T + Gz @ self.R @ Gz.T
        self.mu = np.concatenate([self.mu, inverse_measure(pose, z)])
        self.P = P
        return self.n_landmarks - 1

    # ---- data association -----------------------------------------------
    def observe_known(self, observations: Iterable[Tuple[Hashable, float, float]]) -> None:
        """Observations carry a landmark id, so association is given."""
        for landmark_id, r, phi in observations:
            slot = self._slots.get(landmark_id)
            if slot is None:
                self._slots[landmark_id] = self.add_landmark((r, phi))
            else:
                self.update((r, phi), slot)

    def observe_unknown(
        self,
        observations: Iterable[Tuple[float, float]],
        gate_associate: float = GATE_ASSOCIATE,
        gate_new: float = GATE_NEW,
    ) -> List[Optional[int]]:
        """Nearest-neighbour association by Mahalanobis distance.

        Returns the slot each observation was matched to, or None when it was
        dropped as ambiguous. A landmark is matched at most once per scan.
        """
        if gate_new < gate_associate:
            raise ValueError("gate_new must be >= gate_associate")
        matched: List[Optional[int]] = []
        used = set()
        for r, phi in observations:
            z = (r, phi)
            best_slot, best_d = None, np.inf
            distances = self.mahalanobis_all(z)
            if len(distances):
                best_slot = int(np.argmin(distances))
                best_d = float(distances[best_slot])
            if best_slot is not None and best_d <= gate_associate:
                if best_slot in used:
                    matched.append(None)
                    continue
                self.update(z, best_slot)
                used.add(best_slot)
                matched.append(best_slot)
            elif best_d >= gate_new:
                slot = self.add_landmark(z)
                used.add(slot)
                matched.append(slot)
            else:
                matched.append(None)
        return matched
