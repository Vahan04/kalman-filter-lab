# Kalman Filter Lab

A small, reproducible Python experiment showing how a Kalman filter removes
measurement noise from motion data.

The simulated object moves with constant velocity. At every time step:

1. The simulator knows the true position and velocity.
2. A sensor measures position with Gaussian noise.
3. The Kalman filter estimates position and velocity from the noisy sensor.

The project exports the data to CSV and creates plots that compare:

- true motion,
- clean measurements,
- noisy measurements,
- Kalman-filter estimates.

## Model

The state is

```text
x = [position, velocity]
```

For a time step `dt`, the constant-velocity transition model is

```text
F = [[1, dt],
     [0,  1]]
```

The sensor measures position only:

```text
z = Hx + noise,  H = [1, 0]
```

The filter uses the standard prediction and update equations:

```text
x_pred = F x
P_pred = F P F^T + Q
K      = P_pred H^T (H P_pred H^T + R)^-1
x      = x_pred + K(z - H x_pred)
P      = (I - K H) P_pred
```

## Run

From this directory:

```bash
python3 -m pip install -r requirements.txt
python3 src/run_experiment.py --seed 7
```

Outputs are written to `results/`:

- `motion_data.csv`
- `kalman_filter_plot.png`
- `position_error_plot.png`
- `metrics.txt`

The default experiment uses a clean simulated trajectory and a noisy sensor.
You can change the number of steps, sensor noise, and process noise:

```bash
python3 src/run_experiment.py \
  --steps 150 \
  --sensor-noise 8 \
  --process-noise 0.05 \
  --seed 7
```

Run tests with:

```bash
python3 -m pytest
```

## Example result

The filter should have a smaller position RMSE than the noisy measurements.
The exact values depend on the selected random seed and noise settings.

## Rocket experiment: multi-rate sensors, Kalman filter + RTS smoother

`src/rocket_kalman_rts.py` reconstructs the vertical trajectory of a model
rocket from sensors that run at different rates. The data is synthetic (not a
real flight), so the true trajectory is known and errors can be measured.

| Sensor | Rate | Role |
|---|---|---|
| Accelerometer + gyroscope | 50 Hz | Input of the prediction step |
| Barometer | 10 Hz | Height correction |
| GPS | 1 Hz | Height correction |

The state is `x = [height, vertical velocity, accelerometer bias]`. The forward
Kalman filter predicts at every 50 Hz step and corrects only when a barometer
or GPS sample exists (no interpolation). Because the flight log is stored on
the chip and processed after landing, a Rauch-Tung-Striebel backward pass then
refines every past estimate using the later measurements:

```text
C_k   = P_k A^T (P_{k+1}^-)^-1
x_k^s = x_k + C_k (x_{k+1}^s - x_{k+1}^-)
P_k^s = P_k + C_k (P_{k+1}^s - P_{k+1}^-) C_k^T
```

Run:

```bash
python3 src/rocket_kalman_rts.py --seed 42
```

Outputs in `results/`: `rocket_kalman_rts.csv`, `rocket_kalman_rts.png`,
`rocket_metrics.txt`.

Reference run (`seed = 42`, 0-2 s):

| | Kalman | RTS |
|---|---|---|
| Height RMSE | 0.692 m | 0.308 m |
| Velocity RMSE | 1.168 m/s | 0.108 m/s |

The accelerometer bias estimate (about 0.38 vs the true 0.18 m/s^2) does not
converge in 2 seconds with only three GPS fixes: the bias and the initial
velocity error are hard to tell apart over such a short interval.
