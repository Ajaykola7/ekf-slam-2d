"""Simulated world: point landmarks, a figure-eight drive, noisy odometry and a
range-bearing sensor. Everything is seeded, so every run can be repeated."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np

from .filter import EKFSLAM
from .models import measure, motion, wrap_angle


@dataclass
class Noise:
    sigma_v: float = 0.2                    # m/s, per control step
    sigma_w: float = 0.1                    # rad/s, per control step
    sigma_r: float = 0.1                    # m
    sigma_phi: float = float(np.deg2rad(1.0))


@dataclass
class SimData:
    dt: float
    controls: np.ndarray                    # (T, 2) commanded v, w
    true_poses: np.ndarray                  # (T + 1, 3)
    observations: List[List[Tuple[int, float, float]]]   # per step: (id, r, phi)
    landmarks: np.ndarray                   # (N, 2)
    noise: Noise = field(default_factory=Noise)


def make_landmarks(n, x_range, y_range, min_separation, rng, max_tries=10000):
    """Uniform random landmarks at least min_separation apart."""
    points: List[np.ndarray] = []
    tries = 0
    while len(points) < n:
        tries += 1
        if tries > max_tries:
            raise RuntimeError("could not place %d landmarks %.2f m apart" % (n, min_separation))
        p = np.array([rng.uniform(*x_range), rng.uniform(*y_range)])
        if all(np.hypot(*(p - q)) >= min_separation for q in points):
            points.append(p)
    return np.array(points)


def figure_eight_controls(n_laps, radius, speed, dt):
    """A left circle then a right circle per lap. Ends exactly where it starts."""
    steps = int(round(2.0 * np.pi * radius / (speed * dt)))
    w = 2.0 * np.pi / (steps * dt)
    lap = [(speed, w)] * steps + [(speed, -w)] * steps
    return np.array(lap * n_laps, dtype=float)


def circle_controls(n_laps, radius, speed, dt):
    steps = int(round(2.0 * np.pi * radius / (speed * dt)))
    w = 2.0 * np.pi / (steps * dt)
    return np.array([(speed, w)] * (steps * n_laps), dtype=float)


def simulate(landmarks, controls, dt, noise, max_range, rng, start=(0.0, 0.0, 0.0)):
    """Drive the true robot with noisy controls and record what the sensor sees."""
    pose = np.array(start, dtype=float)
    poses = [pose.copy()]
    observations = []
    for v, w in controls:
        pose = motion(pose, v + rng.normal(0.0, noise.sigma_v), w + rng.normal(0.0, noise.sigma_w), dt)
        poses.append(pose.copy())
        scan = []
        for j, lm in enumerate(landmarks):
            r, phi = measure(pose, lm)
            if r <= max_range:
                scan.append((
                    j,
                    float(r + rng.normal(0.0, noise.sigma_r)),
                    float(wrap_angle(phi + rng.normal(0.0, noise.sigma_phi))),
                ))
        observations.append(scan)
    return SimData(dt, np.asarray(controls, dtype=float), np.array(poses), observations,
                   np.asarray(landmarks, dtype=float), noise)


def dead_reckoning(data: SimData) -> np.ndarray:
    """Integrate the commanded controls with no correction."""
    pose = data.true_poses[0].copy()
    out = [pose.copy()]
    for v, w in data.controls:
        pose = motion(pose, v, w, data.dt)
        out.append(pose.copy())
    return np.array(out)


@dataclass
class SlamRun:
    poses: np.ndarray           # (T + 1, 3) estimated
    pose_covs: np.ndarray       # (T + 1, 3, 3)
    filter: EKFSLAM


def run_slam(data: SimData, known_association: bool = True) -> SlamRun:
    n = data.noise
    ekf = EKFSLAM(data.true_poses[0], n.sigma_v, n.sigma_w, n.sigma_r, n.sigma_phi)
    poses = [ekf.pose]
    covs = [ekf.pose_cov]
    for (v, w), scan in zip(data.controls, data.observations):
        ekf.predict(v, w, data.dt)
        if known_association:
            ekf.observe_known(scan)
        else:
            ekf.observe_unknown([(r, phi) for _, r, phi in scan])
        poses.append(ekf.pose)
        covs.append(ekf.pose_cov)
    return SlamRun(np.array(poses), np.array(covs), ekf)
