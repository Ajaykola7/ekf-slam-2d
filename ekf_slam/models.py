"""Motion and measurement models for a planar robot, with their Jacobians.

Pose is (x, y, heading). Controls are (v, w): forward speed and turn rate.
A measurement is (range, bearing) to a point landmark, bearing relative to
the robot's heading.
"""
from __future__ import annotations

import numpy as np

_MIN_RANGE_SQ = 1e-12


def wrap_angle(angle):
    """Wrap an angle (or array of angles) to [-pi, pi)."""
    return (np.asarray(angle, dtype=float) + np.pi) % (2.0 * np.pi) - np.pi


def motion(pose, v, w, dt):
    """Midpoint-integrated unicycle model."""
    x, y, th = pose
    th_mid = th + 0.5 * w * dt
    return np.array([
        x + v * dt * np.cos(th_mid),
        y + v * dt * np.sin(th_mid),
        float(wrap_angle(th + w * dt)),
    ])


def motion_jacobians(pose, v, w, dt):
    """Return (F, V): d(motion)/d(pose) and d(motion)/d(v, w)."""
    th_mid = pose[2] + 0.5 * w * dt
    s, c = np.sin(th_mid), np.cos(th_mid)
    F = np.array([
        [1.0, 0.0, -v * dt * s],
        [0.0, 1.0, v * dt * c],
        [0.0, 0.0, 1.0],
    ])
    V = np.array([
        [dt * c, -0.5 * v * dt * dt * s],
        [dt * s, 0.5 * v * dt * dt * c],
        [0.0, dt],
    ])
    return F, V


def measure(pose, landmark):
    """Range and bearing from a pose to a landmark."""
    dx = landmark[0] - pose[0]
    dy = landmark[1] - pose[1]
    return np.array([np.hypot(dx, dy), float(wrap_angle(np.arctan2(dy, dx) - pose[2]))])


def measure_jacobians(pose, landmark):
    """Return (Hr, Hl): d(measure)/d(pose) and d(measure)/d(landmark)."""
    dx = landmark[0] - pose[0]
    dy = landmark[1] - pose[1]
    q = max(dx * dx + dy * dy, _MIN_RANGE_SQ)
    r = np.sqrt(q)
    Hr = np.array([
        [-dx / r, -dy / r, 0.0],
        [dy / q, -dx / q, -1.0],
    ])
    Hl = np.array([
        [dx / r, dy / r],
        [-dy / q, dx / q],
    ])
    return Hr, Hl


def inverse_measure(pose, z):
    """Landmark position implied by a measurement taken from a pose."""
    r, phi = z
    a = pose[2] + phi
    return np.array([pose[0] + r * np.cos(a), pose[1] + r * np.sin(a)])


def inverse_measure_jacobians(pose, z):
    """Return (Gr, Gz): d(inverse_measure)/d(pose) and d(inverse_measure)/d(z)."""
    r, phi = z
    a = pose[2] + phi
    s, c = np.sin(a), np.cos(a)
    Gr = np.array([
        [1.0, 0.0, -r * s],
        [0.0, 1.0, r * c],
    ])
    Gz = np.array([
        [c, -r * s],
        [s, r * c],
    ])
    return Gr, Gz
