"""Run EKF-SLAM on the simulated figure-eight drive.

    python3 run_demo.py                 # one run, plot, and a 50-run Monte Carlo table
    python3 run_demo.py --runs 10 --no-plot
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from ekf_slam import Noise, dead_reckoning, figure_eight_controls, make_landmarks, run_slam, simulate
from ekf_slam.metrics import (
    heading_rmse,
    landmark_rmse_known,
    landmark_rmse_nearest,
    pose_nees,
    position_rmse,
)

DT = 0.1
RADIUS = 6.0
SPEED = 1.0
LAPS = 2
MAX_RANGE = 6.0
N_LANDMARKS = 30
HERE = os.path.dirname(os.path.abspath(__file__))


def make_run(seed: int):
    rng = np.random.default_rng(seed)
    landmarks = make_landmarks(N_LANDMARKS, (-10.0, 10.0), (-16.0, 16.0), 2.0, rng)
    controls = figure_eight_controls(LAPS, RADIUS, SPEED, DT)
    return simulate(landmarks, controls, DT, Noise(), MAX_RANGE, rng)


def evaluate(seed: int) -> dict:
    data = make_run(seed)
    dr = dead_reckoning(data)
    known = run_slam(data, known_association=True)
    unknown = run_slam(data, known_association=False)
    seen = len({lid for scan in data.observations for lid, _, _ in scan})
    return {
        "seed": seed,
        "landmarks_seen": seen,
        "dead_reckoning_pos_rmse": position_rmse(dr, data.true_poses),
        "known_pos_rmse": position_rmse(known.poses, data.true_poses),
        "known_heading_rmse_deg": float(np.rad2deg(heading_rmse(known.poses, data.true_poses))),
        "known_landmark_rmse": landmark_rmse_known(known.filter, data.landmarks),
        "known_mean_nees": float(np.nanmean(pose_nees(known.poses, known.pose_covs, data.true_poses))),
        "unknown_pos_rmse": position_rmse(unknown.poses, data.true_poses),
        "unknown_landmark_rmse": landmark_rmse_nearest(unknown.filter, data.landmarks),
        "unknown_landmarks_mapped": unknown.filter.n_landmarks,
    }


def monte_carlo(runs: int):
    rows = [evaluate(seed) for seed in range(runs)]

    def mean(key):
        return float(np.mean([r[key] for r in rows]))

    summary = {
        "runs": runs,
        "dead_reckoning_pos_rmse": mean("dead_reckoning_pos_rmse"),
        "known_pos_rmse": mean("known_pos_rmse"),
        "known_heading_rmse_deg": mean("known_heading_rmse_deg"),
        "known_landmark_rmse": mean("known_landmark_rmse"),
        "known_mean_nees": mean("known_mean_nees"),
        "unknown_pos_rmse": mean("unknown_pos_rmse"),
        "unknown_landmark_rmse": mean("unknown_landmark_rmse"),
        "unknown_exact_landmark_count": sum(
            r["unknown_landmarks_mapped"] == r["landmarks_seen"] for r in rows),
    }
    return rows, summary


def write_report(rows, summary) -> str:
    lines = [
        "| Method | Position RMSE (m) | Landmark RMSE (m) |",
        "|---|---|---|",
        "| Dead reckoning (odometry only) | %.2f | n/a |" % summary["dead_reckoning_pos_rmse"],
        "| EKF-SLAM, known association | %.2f | %.2f |" % (
            summary["known_pos_rmse"], summary["known_landmark_rmse"]),
        "| EKF-SLAM, unknown association | %.2f | %.2f |" % (
            summary["unknown_pos_rmse"], summary["unknown_landmark_rmse"]),
        "",
        "Mean over %d seeded runs. Heading RMSE with known association: %.2f deg." % (
            summary["runs"], summary["known_heading_rmse_deg"]),
        "Mean pose NEES with known association: %.2f (a consistent filter gives 3)." % (
            summary["known_mean_nees"]),
        "Unknown association mapped exactly the landmarks that were seen in %d of %d runs." % (
            summary["unknown_exact_landmark_count"], summary["runs"]),
    ]
    text = "\n".join(lines) + "\n"
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "monte_carlo.md"), "w") as f:
        f.write(text)
    with open(os.path.join(HERE, "results", "monte_carlo.json"), "w") as f:
        json.dump({"summary": summary, "runs": rows}, f, indent=1)
    return text


def covariance_ellipse(mean, cov, n_sigma=3.0, points=60):
    vals, vecs = np.linalg.eigh(cov)
    vals = np.clip(vals, 0.0, None)
    t = np.linspace(0.0, 2.0 * np.pi, points)
    circle = np.stack([np.cos(t), np.sin(t)])
    return (mean[:, None] + n_sigma * vecs @ (np.sqrt(vals)[:, None] * circle)).T


def plot(seed: int, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = make_run(seed)
    dr = dead_reckoning(data)
    run = run_slam(data, known_association=True)
    ekf = run.filter

    fig, ax = plt.subplots(figsize=(7.2, 8.4))
    ax.plot(data.true_poses[:, 0], data.true_poses[:, 1], color="#222222", lw=2.0, label="True path")
    ax.plot(dr[:, 0], dr[:, 1], color="#d95f02", lw=1.2, ls="--", label="Dead reckoning")
    ax.plot(run.poses[:, 0], run.poses[:, 1], color="#1b9e77", lw=1.4, label="EKF-SLAM estimate")
    ax.scatter(data.landmarks[:, 0], data.landmarks[:, 1], marker="*", s=90, color="#444444",
               label="True landmarks", zorder=3)
    first = True
    for j in range(len(data.landmarks)):
        slot = ekf.slot_of(j)
        if slot is None:
            continue
        mean = ekf.landmark(slot)
        ell = covariance_ellipse(mean, ekf.landmark_cov(slot))
        ax.plot(ell[:, 0], ell[:, 1], color="#7570b3", lw=1.0)
        ax.scatter([mean[0]], [mean[1]], marker="+", s=60, color="#7570b3", zorder=4,
                   label="Estimated landmarks (3-sigma)" if first else None)
        first = False
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("EKF-SLAM on a figure-eight drive (seed %d)" % seed)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2, frameon=False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=130, metadata={"Software": None})
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=int, default=50, help="Monte Carlo runs (default 50)")
    parser.add_argument("--seed", type=int, default=3, help="seed for the plotted run")
    parser.add_argument("--no-plot", action="store_true", help="skip the figure (no matplotlib needed)")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least 1")

    rows, summary = monte_carlo(args.runs)
    print(write_report(rows, summary))
    if not args.no_plot:
        out = os.path.join(HERE, "docs", "ekf_slam.png")
        plot(args.seed, out)
        print("wrote", out)


if __name__ == "__main__":
    main()
