import unittest

import numpy as np

from ekf_slam.models import (
    inverse_measure,
    inverse_measure_jacobians,
    measure,
    measure_jacobians,
    motion,
    motion_jacobians,
    wrap_angle,
)


def numeric_jacobian(f, x, eps=1e-6, angle_rows=()):
    """Central-difference Jacobian. Rows listed in angle_rows are wrapped."""
    x = np.asarray(x, dtype=float)
    cols = []
    for i in range(len(x)):
        step = np.zeros_like(x)
        step[i] = eps
        diff = np.asarray(f(x + step)) - np.asarray(f(x - step))
        for row in angle_rows:
            diff[row] = wrap_angle(diff[row])
        cols.append(diff / (2.0 * eps))
    return np.stack(cols, axis=1)


class WrapAngle(unittest.TestCase):
    def test_range_and_equivalence(self):
        for a in np.linspace(-20.0, 20.0, 401):
            w = float(wrap_angle(a))
            self.assertGreaterEqual(w, -np.pi)
            self.assertLess(w, np.pi)
            self.assertAlmostEqual(np.cos(w), np.cos(a), places=12)
            self.assertAlmostEqual(np.sin(w), np.sin(a), places=12)

    def test_arrays(self):
        out = wrap_angle(np.array([0.0, 3.0 * np.pi, -3.0 * np.pi]))
        np.testing.assert_allclose(out, [0.0, -np.pi, -np.pi], atol=1e-12)


class Jacobians(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def random_pose(self):
        return np.array([self.rng.uniform(-5, 5), self.rng.uniform(-5, 5), self.rng.uniform(-3, 3)])

    def test_motion(self):
        for _ in range(50):
            pose = self.random_pose()
            v, w, dt = self.rng.uniform(-2, 2), self.rng.uniform(-1, 1), self.rng.uniform(0.01, 0.5)
            F, V = motion_jacobians(pose, v, w, dt)
            F_num = numeric_jacobian(lambda p: motion(p, v, w, dt), pose, angle_rows=(2,))
            V_num = numeric_jacobian(lambda u: motion(pose, u[0], u[1], dt), [v, w], angle_rows=(2,))
            np.testing.assert_allclose(F, F_num, atol=1e-7)
            np.testing.assert_allclose(V, V_num, atol=1e-7)

    def test_measure(self):
        for _ in range(50):
            pose = self.random_pose()
            lm = pose[:2] + self.rng.uniform(0.5, 8.0) * np.array([1.0, 0.0]) + self.rng.uniform(-3, 3, 2)
            if np.hypot(*(lm - pose[:2])) < 0.3:
                continue
            Hr, Hl = measure_jacobians(pose, lm)
            Hr_num = numeric_jacobian(lambda p: measure(p, lm), pose, angle_rows=(1,))
            Hl_num = numeric_jacobian(lambda l: measure(pose, l), lm, angle_rows=(1,))
            np.testing.assert_allclose(Hr, Hr_num, atol=1e-6)
            np.testing.assert_allclose(Hl, Hl_num, atol=1e-6)

    def test_inverse_measure(self):
        for _ in range(50):
            pose = self.random_pose()
            z = np.array([self.rng.uniform(0.5, 8.0), self.rng.uniform(-3, 3)])
            Gr, Gz = inverse_measure_jacobians(pose, z)
            Gr_num = numeric_jacobian(lambda p: inverse_measure(p, z), pose)
            Gz_num = numeric_jacobian(lambda m: inverse_measure(pose, m), z)
            np.testing.assert_allclose(Gr, Gr_num, atol=1e-7)
            np.testing.assert_allclose(Gz, Gz_num, atol=1e-7)

    def test_measure_at_zero_range_is_finite(self):
        Hr, Hl = measure_jacobians([1.0, 2.0, 0.3], [1.0, 2.0])
        self.assertTrue(np.all(np.isfinite(Hr)))
        self.assertTrue(np.all(np.isfinite(Hl)))


class RoundTrip(unittest.TestCase):
    def test_inverse_measure_undoes_measure(self):
        rng = np.random.default_rng(1)
        for _ in range(100):
            pose = np.array([rng.uniform(-5, 5), rng.uniform(-5, 5), rng.uniform(-3, 3)])
            lm = rng.uniform(-10, 10, 2)
            np.testing.assert_allclose(inverse_measure(pose, measure(pose, lm)), lm, atol=1e-9)

    def test_motion_straight_and_turn(self):
        np.testing.assert_allclose(motion([0, 0, 0], 2.0, 0.0, 0.5), [1.0, 0.0, 0.0], atol=1e-12)
        # A full circle in many small steps comes back to the start.
        pose = np.array([0.0, 0.0, 0.0])
        steps = 1000
        dt = 0.01
        w = 2.0 * np.pi / (steps * dt)
        for _ in range(steps):
            pose = motion(pose, 1.0, w, dt)
        np.testing.assert_allclose(pose[:2], [0.0, 0.0], atol=1e-9)
        self.assertAlmostEqual(float(wrap_angle(pose[2])), 0.0, places=9)


if __name__ == "__main__":
    unittest.main()
