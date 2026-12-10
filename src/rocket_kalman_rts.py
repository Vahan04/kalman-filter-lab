"""Rocket vertical trajectory from multi-rate sensors: Kalman filter + RTS smoother.

Synthetic, reproducible experiment (not real flight data):

- accelerometer and gyroscope at 50 Hz drive the prediction step,
- barometer (10 Hz) and GPS (1 Hz) correct the height asynchronously,
- the forward Kalman filter is followed by a Rauch-Tung-Striebel
  backward pass, because the flight log is processed after landing.

State: x = [height, vertical velocity, accelerometer bias].
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

G0 = 9.80665


def simulate_flight(
    duration: float = 2.0,
    dt: float = 0.02,
    baro_every: int = 5,
    gps_every: int = 50,
    acc_noise: float = 0.25,
    acc_bias: float = 0.18,
    baro_noise: float = 0.8,
    gps_noise: float = 3.0,
    seed: int = 42,
) -> dict[str, object]:
    """Create the true trajectory and noisy sensor readings."""
    if dt <= 0 or duration <= 0:
        raise ValueError("dt and duration must be positive")
    if baro_every < 1 or gps_every < 1:
        raise ValueError("sensor periods must be at least one step")

    t = np.arange(0, duration + dt / 2, dt)
    n = len(t)
    rng = np.random.default_rng(seed)

    # True vertical acceleration (thrust, gravity and drag already combined).
    a_true = 18 + 3 * np.sin(np.pi * t)
    v_true = np.zeros(n)
    h_true = np.zeros(n)
    for k in range(1, n):
        v_true[k] = v_true[k - 1] + 0.5 * (a_true[k] + a_true[k - 1]) * dt
        h_true[k] = h_true[k - 1] + 0.5 * (v_true[k] + v_true[k - 1]) * dt

    # Gyroscope: small pitch angle, bias assumed calibrated and removed.
    theta_true = np.deg2rad(2) * np.sin(np.pi * t / 2)
    theta_dot = np.gradient(theta_true, dt)
    gyro_bias = np.deg2rad(0.03)
    gyro = theta_dot + gyro_bias + rng.normal(0, np.deg2rad(0.10), n)
    theta_est = np.zeros(n)
    for k in range(1, n):
        theta_est[k] = theta_est[k - 1] + 0.5 * (gyro[k] + gyro[k - 1] - 2 * gyro_bias) * dt

    # Accelerometer in the body frame, rotated back to the vertical axis.
    specific_force = a_true + G0
    acc_x = -np.sin(theta_true) * specific_force + rng.normal(0, 0.04, n)
    acc_z = np.cos(theta_true) * specific_force + acc_bias + rng.normal(0, acc_noise, n)
    acc_vertical = -np.sin(theta_est) * acc_x + np.cos(theta_est) * acc_z - G0

    baro_idx = np.arange(0, n, baro_every)
    gps_idx = np.arange(0, n, gps_every)
    baro = h_true[baro_idx] + rng.normal(0, baro_noise, len(baro_idx))
    gps = h_true[gps_idx] + rng.normal(0, gps_noise, len(gps_idx))

    return {
        "time": t,
        "dt": dt,
        "true_acceleration": a_true,
        "true_velocity": v_true,
        "true_height": h_true,
        "true_acc_bias": acc_bias,
        "acc_vertical": acc_vertical,
        "baro": dict(zip(baro_idx.tolist(), baro)),
        "gps": dict(zip(gps_idx.tolist(), gps)),
        "acc_noise": acc_noise,
        "baro_noise": baro_noise,
        "gps_noise": gps_noise,
    }


def model_matrices(
    dt: float, acc_noise: float, bias_drift: float = 0.02
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Discrete model x[k+1] = A x[k] + B u[k] + w, measurement z = H x + v."""
    a = np.array([[1, dt, -0.5 * dt**2], [0, 1, -dt], [0, 0, 1]], dtype=float)
    b = np.array([0.5 * dt**2, dt, 0.0])
    h = np.array([[1.0, 0.0, 0.0]])
    g = b.reshape(3, 1)
    q = acc_noise**2 * (g @ g.T)
    q[2, 2] += bias_drift**2 * dt
    return a, b, h, q


def kalman_rts(
    data: dict[str, object],
    initial_covariance: tuple[float, float, float] = (4.0, 25.0, 0.5),
) -> dict[str, np.ndarray]:
    """Forward Kalman filter with asynchronous updates, then RTS smoothing."""
    dt = float(data["dt"])
    u = np.asarray(data["acc_vertical"])
    n = len(u)
    a, b, h, q = model_matrices(dt, float(data["acc_noise"]))
    sensors = [
        (data["baro"], float(data["baro_noise"]) ** 2),
        (data["gps"], float(data["gps_noise"]) ** 2),
    ]
    identity = np.eye(3)

    x = np.zeros(3)
    p = np.diag(initial_covariance)
    xf = np.zeros((n, 3))
    pf = np.zeros((n, 3, 3))
    xp = np.zeros((n, 3))
    pp = np.zeros((n, 3, 3))

    for k in range(n):
        if k > 0:
            x = a @ x + b * u[k - 1]
            p = a @ p @ a.T + q
        xp[k], pp[k] = x, p
        # Barometer first, then GPS, only when a sample exists at this step.
        for samples, r in sensors:
            z = samples.get(k)
            if z is None:
                continue
            s = float((h @ p @ h.T)[0, 0] + r)
            gain = p @ h.T / s
            x = x + gain[:, 0] * (z - float((h @ x)[0]))
            p = (identity - gain @ h) @ p @ (identity - gain @ h).T + r * (gain @ gain.T)
        xf[k], pf[k] = x, p

    xs, ps = xf.copy(), pf.copy()
    for k in range(n - 2, -1, -1):
        c = pf[k] @ a.T @ np.linalg.inv(pp[k + 1])
        xs[k] = xf[k] + c @ (xs[k + 1] - xp[k + 1])
        ps[k] = pf[k] + c @ (ps[k + 1] - pp[k + 1]) @ c.T

    return {"filtered": xf, "filtered_cov": pf, "smoothed": xs, "smoothed_cov": ps}


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def compute_metrics(data: dict[str, object], est: dict[str, np.ndarray]) -> dict[str, float]:
    h, v = data["true_height"], data["true_velocity"]
    xf, xs = est["filtered"], est["smoothed"]
    metrics = {
        "height_rmse_kalman": rmse(h, xf[:, 0]),
        "height_rmse_rts": rmse(h, xs[:, 0]),
        "velocity_rmse_kalman": rmse(v, xf[:, 1]),
        "velocity_rmse_rts": rmse(v, xs[:, 1]),
        "final_bias_estimate": float(xf[-1, 2]),
    }
    metrics["height_improvement_percent"] = 100 * (
        1 - metrics["height_rmse_rts"] / metrics["height_rmse_kalman"]
    )
    metrics["velocity_improvement_percent"] = 100 * (
        1 - metrics["velocity_rmse_rts"] / metrics["velocity_rmse_kalman"]
    )
    return metrics


def save_outputs(
    data: dict[str, object], est: dict[str, np.ndarray], output_dir: Path
) -> dict[str, float]:
    output_dir.mkdir(parents=True, exist_ok=True)
    t = data["time"]
    xf, xs = est["filtered"], est["smoothed"]
    baro, gps = data["baro"], data["gps"]

    with (output_dir / "rocket_kalman_rts.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["k", "t", "h_true", "a_input", "baro", "gps", "h_kf", "v_kf", "h_rts", "v_rts"]
        )
        for k in range(len(t)):
            writer.writerow(
                [k, f"{t[k]:.2f}", data["true_height"][k], data["acc_vertical"][k],
                 baro.get(k, ""), gps.get(k, ""), xf[k, 0], xf[k, 1], xs[k, 0], xs[k, 1]]
            )

    metrics = compute_metrics(data, est)
    (output_dir / "rocket_metrics.txt").write_text(
        "\n".join(f"{key}: {value:.6f}" for key, value in metrics.items()) + "\n",
        encoding="utf-8",
    )

    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    axes[0].plot(t, data["true_height"], color="red", linewidth=2, label="True")
    axes[0].plot(t, xf[:, 0], label="Kalman")
    axes[0].plot(t, xs[:, 0], label="RTS")
    axes[0].scatter(t[list(baro)], list(baro.values()), s=14, label="Barometer")
    axes[0].scatter(t[list(gps)], list(gps.values()), marker="x", s=50, label="GPS")
    axes[0].set_ylabel("Height (m)")
    axes[1].plot(t, data["true_velocity"], color="red", linewidth=2, label="True")
    axes[1].plot(t, xf[:, 1], label="Kalman")
    axes[1].plot(t, xs[:, 1], label="RTS")
    axes[1].set_ylabel("Vertical velocity (m/s)")
    axes[1].set_xlabel("Time (s)")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend()
    fig.suptitle("Rocket: Kalman filter vs RTS smoother")
    fig.tight_layout()
    fig.savefig(output_dir / "rocket_kalman_rts.png", dpi=160)
    plt.close(fig)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    data = simulate_flight(duration=args.duration, seed=args.seed)
    est = kalman_rts(data)
    metrics = save_outputs(data, est, args.output_dir)
    print(f"Height RMSE   Kalman {metrics['height_rmse_kalman']:.4f} m, "
          f"RTS {metrics['height_rmse_rts']:.4f} m")
    print(f"Velocity RMSE Kalman {metrics['velocity_rmse_kalman']:.4f} m/s, "
          f"RTS {metrics['velocity_rmse_rts']:.4f} m/s")
    print(f"Accelerometer bias estimate {metrics['final_bias_estimate']:.3f} m/s^2 "
          f"(true {data['true_acc_bias']})")
    print(f"Saved results to {args.output_dir}")


if __name__ == "__main__":
    main()
