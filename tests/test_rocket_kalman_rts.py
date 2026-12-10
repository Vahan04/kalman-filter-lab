import numpy as np

from src.rocket_kalman_rts import compute_metrics, kalman_rts, simulate_flight


def test_reference_run_matches_published_numbers():
    data = simulate_flight(seed=42)
    metrics = compute_metrics(data, kalman_rts(data))
    assert abs(data["true_height"][-1] - 37.90923096) < 1e-6
    assert abs(metrics["height_rmse_kalman"] - 0.69174185) < 1e-6
    assert abs(metrics["height_rmse_rts"] - 0.30830469) < 1e-6
    assert abs(metrics["velocity_rmse_kalman"] - 1.16806202) < 1e-6
    assert abs(metrics["velocity_rmse_rts"] - 0.10819569) < 1e-6


def test_sensors_arrive_at_their_own_rates():
    data = simulate_flight(seed=1)
    assert len(data["time"]) == 101
    assert sorted(data["baro"]) == list(range(0, 101, 5))
    assert sorted(data["gps"]) == [0, 50, 100]


def test_smoother_beats_filter_on_average():
    wins = 0
    for seed in range(20):
        data = simulate_flight(seed=seed)
        m = compute_metrics(data, kalman_rts(data))
        wins += m["height_rmse_rts"] < m["height_rmse_kalman"]
    assert wins >= 15


def test_smoothed_covariance_is_not_larger():
    data = simulate_flight(seed=3)
    est = kalman_rts(data)
    pf = est["filtered_cov"][:, 0, 0]
    ps = est["smoothed_cov"][:, 0, 0]
    assert np.all(ps <= pf + 1e-12)
