import unittest

import numpy as np

from ekf_slam import (
    EKFSLAM,
    Noise,
    circle_controls,
    dead_reckoning,
    figure_eight_controls,
    make_landmarks,
    run_slam,
    simulate,
)
from ekf_slam.metrics import landmark_rmse_known, landmark_rmse_nearest, pose_nees, position_rmse
from ekf_slam.models import measure

DT = 0.1


def figure_eight_run(seed, noise=None, laps=1, n_landmarks=30):
    rng = np.random.default_rng(seed)
    landmarks = make_landmarks(n_landmarks, (-10.0, 10.0), (-16.0, 16.0), 2.0, rng)
    controls = figure_eight_controls(laps, 6.0, 1.0, DT)
    return simulate(landmarks, controls, DT, noise or Noise(), 6.0, rng)


class Structure(unittest.TestCase):
    def test_rejects_bad_shapes(self):
        with self.assertRaises(ValueError):
            EKFSLAM([0, 0], 0.1, 0.1, 0.1, 0.1)
        with self.assertRaises(ValueError):
            EKFSLAM([0, 0, 0], 0.1, 0.1, 0.1, 0.1, pose_cov=np.eye(2))

    def test_add_landmark_grows_state_and_keeps_correlation(self):
        ekf = EKFSLAM([1.0, 2.0, 0.5], 0.2, 0.1, 0.1, 0.02, pose_cov=np.diag([0.2, 0.3, 0.05]))
        slot = ekf.add_landmark((4.0, 0.3))
        self.assertEqual(slot, 0)
        self.assertEqual(ekf.n_landmarks, 1)
        self.assertEqual(ekf.P.shape, (5, 5))
        np.testing.assert_allclose(ekf.P, ekf.P.T, atol=1e-12)
        self.assertGreater(np.min(np.linalg.eigvalsh(ekf.P)), 0.0)
        # A landmark placed from an uncertain pose must be correlated with that pose.
        self.assertGreater(np.abs(ekf.P[3:, :3]).max(), 1e-3)
        # Its predicted measurement is the one it was created from.
        np.testing.assert_allclose(measure(ekf.pose, ekf.landmark(0)), [4.0, 0.3], atol=1e-9)

    def test_landmark_index_errors(self):
        ekf = EKFSLAM([0, 0, 0], 0.1, 0.1, 0.1, 0.1)
        with self.assertRaises(IndexError):
            ekf.landmark(0)
        with self.assertRaises(IndexError):
            ekf.update((1.0, 0.0), 0)

    def test_update_shrinks_uncertainty(self):
        ekf = EKFSLAM([0, 0, 0], 0.2, 0.1, 0.1, 0.02, pose_cov=np.diag([0.5, 0.5, 0.1]))
        ekf.add_landmark((5.0, 0.2))
        before = np.trace(ekf.P)
        ekf.update((5.05, 0.21), 0)
        self.assertLess(np.trace(ekf.P), before)

    def test_vectorised_distance_matches_scalar(self):
        data = figure_eight_run(4)
        ekf = EKFSLAM(data.true_poses[0], 0.2, 0.1, 0.1, 0.02)
        for (v, w), scan in list(zip(data.controls, data.observations))[:150]:
            ekf.predict(v, w, DT)
            ekf.observe_known(scan)
        self.assertGreater(ekf.n_landmarks, 3)
        z = (3.7, -0.4)
        expected = [ekf.mahalanobis(z, s) for s in range(ekf.n_landmarks)]
        np.testing.assert_allclose(ekf.mahalanobis_all(z), expected, rtol=1e-9)

    def test_gates_must_be_ordered(self):
        ekf = EKFSLAM([0, 0, 0], 0.1, 0.1, 0.1, 0.1)
        with self.assertRaises(ValueError):
            ekf.observe_unknown([(1.0, 0.0)], gate_associate=10.0, gate_new=5.0)


class Accuracy(unittest.TestCase):
    def test_exact_without_noise(self):
        quiet = Noise(0.0, 0.0, 0.0, 0.0)
        data = figure_eight_run(0, noise=quiet)
        # The filter still needs non-zero noise parameters to stay well conditioned.
        data.noise = Noise(0.05, 0.05, 0.05, 0.01)
        run = run_slam(data)
        np.testing.assert_allclose(run.poses[:, :2], data.true_poses[:, :2], atol=1e-8)
        self.assertLess(landmark_rmse_known(run.filter, data.landmarks), 1e-8)

    def test_covariance_stays_symmetric_positive(self):
        data = figure_eight_run(1)
        n = data.noise
        ekf = EKFSLAM(data.true_poses[0], n.sigma_v, n.sigma_w, n.sigma_r, n.sigma_phi)
        for (v, w), scan in zip(data.controls, data.observations):
            ekf.predict(v, w, DT)
            ekf.observe_known(scan)
            np.testing.assert_allclose(ekf.P, ekf.P.T, atol=1e-10)
            self.assertGreater(np.min(np.linalg.eigvalsh(ekf.P)), -1e-9)
        self.assertTrue(np.all(np.isfinite(ekf.mu)))

    def test_beats_dead_reckoning(self):
        slam, odom = [], []
        for seed in range(8):
            data = figure_eight_run(seed)
            slam.append(position_rmse(run_slam(data).poses, data.true_poses))
            odom.append(position_rmse(dead_reckoning(data), data.true_poses))
        self.assertLess(np.mean(slam), 0.25 * np.mean(odom))
        self.assertLess(np.mean(slam), 0.3)

    def test_map_is_accurate(self):
        errors = []
        for seed in range(8):
            data = figure_eight_run(seed)
            errors.append(landmark_rmse_known(run_slam(data).filter, data.landmarks))
        self.assertLess(np.mean(errors), 0.3)

    def test_nees_is_in_a_sane_band(self):
        values = []
        for seed in range(8):
            data = figure_eight_run(seed)
            run = run_slam(data)
            values.append(np.nanmean(pose_nees(run.poses, run.pose_covs, data.true_poses)))
        mean_nees = float(np.mean(values))
        # 3 is ideal. EKF-SLAM runs somewhat over-confident; a broken filter is off by orders of magnitude.
        self.assertGreater(mean_nees, 1.0)
        self.assertLess(mean_nees, 12.0)


class LoopClosure(unittest.TestCase):
    def test_seeing_old_landmarks_again_collapses_uncertainty(self):
        rng = np.random.default_rng(5)
        # Landmarks only near the start, sensor range short: the robot drives blind
        # for most of the circle, then comes back to the landmarks it began with.
        landmarks = np.array([[1.5, -1.0], [2.0, 1.0], [-1.0, 1.5], [0.5, 2.0]])
        controls = circle_controls(1, 6.0, 1.0, DT)
        data = simulate(landmarks, controls, DT, Noise(), 3.0, rng)
        run = run_slam(data)
        traces = np.array([np.trace(c[:2, :2]) for c in run.pose_covs])
        seen = np.array([False] + [len(s) > 0 for s in data.observations])
        blind = np.where(~seen)[0]
        self.assertGreater(len(blind), 100)
        peak = traces[blind].max()
        self.assertLess(traces[-1], 0.2 * peak)
        self.assertLess(np.hypot(*(run.poses[-1, :2] - data.true_poses[-1, :2])), 0.5)


class UnknownAssociation(unittest.TestCase):
    def test_recovers_the_right_landmarks(self):
        for seed in range(5):
            data = figure_eight_run(seed)
            seen = {lid for scan in data.observations for lid, _, _ in scan}
            run = run_slam(data, known_association=False)
            self.assertEqual(run.filter.n_landmarks, len(seen))
            self.assertLess(landmark_rmse_nearest(run.filter, data.landmarks), 0.5)
            self.assertLess(position_rmse(run.poses, data.true_poses), 0.5)

    def test_first_observation_always_starts_a_landmark(self):
        ekf = EKFSLAM([0, 0, 0], 0.2, 0.1, 0.1, 0.02)
        self.assertEqual(ekf.observe_unknown([(4.0, 0.1)]), [0])
        # The same reading again matches it instead of creating a second one.
        self.assertEqual(ekf.observe_unknown([(4.0, 0.1)]), [0])
        self.assertEqual(ekf.n_landmarks, 1)

    def test_one_landmark_is_matched_once_per_scan(self):
        ekf = EKFSLAM([0, 0, 0], 0.2, 0.1, 0.1, 0.02)
        ekf.observe_unknown([(4.0, 0.1)])
        self.assertEqual(ekf.observe_unknown([(4.0, 0.1), (4.01, 0.1)]), [0, None])


class Simulation(unittest.TestCase):
    def test_figure_eight_closes(self):
        controls = figure_eight_controls(1, 6.0, 1.0, DT)
        data = simulate(np.zeros((0, 2)), controls, DT, Noise(0, 0, 0, 0), 6.0, np.random.default_rng(0))
        np.testing.assert_allclose(data.true_poses[-1, :2], [0.0, 0.0], atol=1e-9)

    def test_same_seed_same_data(self):
        a, b = figure_eight_run(9), figure_eight_run(9)
        np.testing.assert_array_equal(a.true_poses, b.true_poses)
        self.assertEqual(a.observations, b.observations)

    def test_sensor_respects_max_range(self):
        data = figure_eight_run(2)
        for pose, scan in zip(data.true_poses[1:], data.observations):
            for lid, _, _ in scan:
                self.assertLessEqual(np.hypot(*(data.landmarks[lid] - pose[:2])), 6.0 + 1e-9)

    def test_landmark_separation(self):
        pts = make_landmarks(30, (-10.0, 10.0), (-16.0, 16.0), 2.0, np.random.default_rng(3))
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                self.assertGreaterEqual(np.hypot(*(pts[i] - pts[j])), 2.0)
        with self.assertRaises(RuntimeError):
            make_landmarks(50, (0.0, 1.0), (0.0, 1.0), 2.0, np.random.default_rng(3), max_tries=200)


if __name__ == "__main__":
    unittest.main()
