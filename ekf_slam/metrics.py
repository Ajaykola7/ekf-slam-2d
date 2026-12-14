"""Accuracy and consistency metrics."""
from __future__ import annotations

import numpy as np

from .models import wrap_angle


def position_rmse(estimated, truth) -> float:
    d = np.asarray(estimated)[:, :2] - np.asarray(truth)[:, :2]
    return float(np.sqrt(np.mean(np.sum(d * d, axis=1))))


def heading_rmse(estimated, truth) -> float:
    d = wrap_angle(np.asarray(estimated)[:, 2] - np.asarray(truth)[:, 2])
    return float(np.sqrt(np.mean(d * d)))


def pose_nees(estimated, covs, truth) -> np.ndarray:
    """Normalised estimation error squared per step. Steps whose covariance is
    singular (the exactly-known start) are returned as NaN."""
    estimated, covs, truth = np.asarray(estimated), np.asarray(covs), np.asarray(truth)
    out = np.full(len(estimated), np.nan)
    for k in range(len(estimated)):
        e = estimated[k] - truth[k]
        e[2] = wrap_angle(e[2])
        if np.linalg.matrix_rank(covs[k]) < 3:
            continue
        out[k] = float(e @ np.linalg.solve(covs[k], e))
    return out


def landmark_rmse_known(ekf, true_landmarks) -> float:
    """Map error when landmark ids are known. Only landmarks that were seen count."""
    sq = []
    for j, lm in enumerate(true_landmarks):
        slot = ekf.slot_of(j)
        if slot is not None:
            d = ekf.landmark(slot) - lm
            sq.append(float(d @ d))
    return float(np.sqrt(np.mean(sq))) if sq else float("nan")


def landmark_rmse_nearest(ekf, true_landmarks) -> float:
    """Map error without ids: each estimated landmark against its nearest true one."""
    est = ekf.landmarks()
    if len(est) == 0:
        return float("nan")
    true_landmarks = np.asarray(true_landmarks)
    sq = [float(np.min(np.sum((true_landmarks - p) ** 2, axis=1))) for p in est]
    return float(np.sqrt(np.mean(sq)))
