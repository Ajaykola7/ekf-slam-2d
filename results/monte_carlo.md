| Method | Position RMSE (m) | Landmark RMSE (m) |
|---|---|---|
| Dead reckoning (odometry only) | 2.84 | n/a |
| EKF-SLAM, known association | 0.13 | 0.14 |
| EKF-SLAM, unknown association | 0.13 | 0.13 |

Mean over 50 seeded runs. Heading RMSE with known association: 0.98 deg.
Mean pose NEES with known association: 4.67 (a consistent filter gives 3).
Unknown association mapped exactly the landmarks that were seen in 45 of 50 runs.
