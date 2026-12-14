# ekf-slam-2d

EKF-SLAM from scratch: a robot drives a figure-eight through a field of point landmarks, and one extended Kalman filter estimates where the robot is and where every landmark is at the same time.

![EKF-SLAM result](docs/ekf_slam.png)

The orange dashed line is where odometry alone thinks the robot went. The black line is where it really went. The green line is the filter's estimate, and the purple crosses are the landmarks it mapped, each with a 3-sigma uncertainty ellipse.

## Results

Mean over 50 seeded runs of a two-lap, 151-metre drive (`python3 run_demo.py`):

| Method | Position RMSE (m) | Landmark RMSE (m) |
|---|---|---|
| Dead reckoning (odometry only) | 2.84 | n/a |
| EKF-SLAM, known association | 0.13 | 0.14 |
| EKF-SLAM, unknown association | 0.13 | 0.13 |

- Heading RMSE with known association: 0.98 degrees.
- Mean pose NEES: 4.67. A perfectly consistent filter gives 3, so this one is somewhat over-confident. That is the known weakness of EKF-SLAM: it linearises around its own estimate.
- With unknown association the filter mapped exactly the landmarks that were seen in 45 of 50 runs. In the other 5 it created one or two duplicates.

Noise used: speed 0.2 m/s and turn rate 0.1 rad/s per control step, range 0.1 m, bearing 1 degree. Sensor range 6 m, 30 landmarks, 10 Hz.

## Quick start

Python 3.9+ and NumPy. Matplotlib is only needed for the figure.

```bash
pip install -r requirements.txt
python3 -m unittest discover -s tests -t .    # 27 tests
python3 run_demo.py                           # 50-run table and the figure, about a minute
python3 run_demo.py --runs 5 --no-plot        # quick check, NumPy only
```

## How it works

The state is one vector, `[x, y, heading, l0x, l0y, l1x, l1y, ...]`, with one covariance matrix over all of it.

| Step | What happens | Code |
|---|---|---|
| Predict | The robot moves by the commanded speed and turn rate. Only the robot rows of the covariance change. | `EKFSLAM.predict` |
| New landmark | A first sighting is placed from the current pose and appended to the state, correlated with the pose it was seen from. | `EKFSLAM.add_landmark` |
| Update | A repeat sighting corrects the robot and, through the correlations, every landmark. Uses the Joseph form so the covariance stays symmetric and positive. | `EKFSLAM.update` |
| Association | Without landmark ids, each reading is matched to the nearest landmark by Mahalanobis distance. Below the 99% chi-square gate it is a match, far above it is a new landmark, in between it is dropped. | `EKFSLAM.observe_unknown` |

Loop closure falls out of the covariance. While the robot drives blind its uncertainty grows; when it sees a landmark it mapped earlier, the correlation pulls the pose back. `tests/test_filter.py::LoopClosure` checks that the position uncertainty drops by more than 80% when that happens.

## What the tests check

- Every Jacobian (motion, measurement, landmark initialisation) against central finite differences
- With zero noise the estimate matches the truth to 1e-8
- The covariance stays symmetric and positive semi-definite at every step of a run
- SLAM beats dead reckoning by at least 4x over 8 seeds
- NEES stays in a sane band
- Unknown association recovers the right number of landmarks
- The vectorised Mahalanobis distance matches the plain one

## Layout

```
ekf_slam/models.py     motion and measurement models with Jacobians
ekf_slam/filter.py     the EKF: predict, update, add landmark, data association
ekf_slam/sim.py        landmarks, figure-eight controls, noisy odometry and sensor
ekf_slam/metrics.py    RMSE and NEES
run_demo.py            Monte Carlo table and the figure
tests/                 27 unit tests
```

## Limits

- Point landmarks with a range-bearing sensor. No raw lidar scans or camera features.
- The update is O(n^2) in the number of landmarks, which is fine for tens of them and not for thousands.
- Nearest-neighbour association has no way to undo a wrong match. Joint compatibility tests or a graph-based back end would be the next step.

## How it was built

Built with [Claude Code](https://claude.com/claude-code), an AI coding agent, as a pair programmer. Every number in this README comes from running the code in this repository.

## License

MIT. See [LICENSE](LICENSE).
