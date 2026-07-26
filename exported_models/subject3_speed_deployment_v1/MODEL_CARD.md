# Subject 3 speed deployment v1 model card

## Artifact identity

- Model version: `subject3_speed_deployment_v1`
- Model role: deployment
- Identity: Subject 3 calibrated deployment model
- Estimator: `RandomForestRegressor(n_estimators=200, max_depth=5, random_state=42)`
- Output: treadmill speed in mph
- Runtime feature contract: frozen 19-feature order from the Subject 1 deployment package

## Intended use

Personalized live treadmill testing for Subject 3 through the LENZ UI runtime.

## Not intended use

- Universal or cross-subject speed estimation
- Independent benchmark reporting
- Medical, safety-critical, or uncertainty-calibrated decisions
- Reliable extrapolation outside 2.0--8.0 mph

## Training data

- 13 approved Subject 3 Day 2 natural-cadence recordings
- Speeds from 2.0 to 8.0 mph at 0.5 mph increments
- 1,185 overlapping 5-second windows with a 2.5-second step
- Manually approved steady-state intervals only
- No excluded, transition, ramp-up, ramp-down, dismount, or stationary windows

- `s3_day2_2mph`: 2 mph, 62 windows, approved trims 26 s start / 5.08 s from end.
- `s3_day2_2p5mph`: 2.5 mph, 49 windows, approved trims 22 s start / 5.75 s from end.
- `s3_day2_3mph`: 3 mph, 68 windows, approved trims 19 s start / 5.52 s from end.
- `s3_day2_3p5mph`: 3.5 mph, 44 windows, approved trims 18 s start / 10.28 s from end.
- `s3_day2_4mph`: 4 mph, 41 windows, approved trims 27 s start / 10.53 s from end.
- `s3_day2_4p5mph`: 4.5 mph, 112 windows, approved trims 62 s start / 15.15 s from end.
- `s3_day2_5mph`: 5 mph, 121 windows, approved trims 25 s start / 16.6 s from end.
- `s3_day2_5p5mph`: 5.5 mph, 75 windows, approved trims 32 s start / 5.27 s from end.
- `s3_day2_6mph`: 6 mph, 119 windows, approved trims 44 s start / 14.24 s from end.
- `s3_day2_6p5mph`: 6.5 mph, 124 windows, approved trims 28 s start / 18.49 s from end.
- `s3_day2_7mph`: 7 mph, 122 windows, approved trims 5 s start / 17.04 s from end.
- `s3_day2_7p5mph`: 7.5 mph, 124 windows, approved trims 43 s start / 18.4 s from end.
- `s3_day2_8mph`: 8 mph, 124 windows, approved trims 57 s start / 16.8 s from end.

## Diagnostic metrics

These values are not independent validation results:

- Training fit: MAE 0.093064 mph, RMSE 0.147573 mph, R2 0.993084
- Internal grouped diagnostic by recording: MAE 0.490334 mph, RMSE 0.533579 mph, R2 0.909581
- Internal leave-one-speed-out diagnostic: MAE 0.426883 mph, RMSE 0.473717 mph, R2 0.928732

## Runtime contract

- Required per-sample columns: `ax_g`, `ay_g`, `az_g`, `gx_dps`, `gy_dps`, `gz_dps`
- Accelerometer units: g
- Gyroscope units: degrees per second
- Nominal rate: 200 Hz
- First prediction after 1,000 accepted samples
- Subsequent prediction readiness every 500 accepted samples
- `timestamp_sec` and `t_sec` are supported
- Timestamp reversal or a gap above 0.05 seconds resets the buffer
- No scaler, imputer, normalization, or runtime research-module dependency

## Golden parity fixtures

- `low_speed`: `s3_day2_2mph` window 31 (2 mph), expected prediction 2.002500 mph.
- `mid_speed`: `s3_day2_5mph` window 60 (5 mph), expected prediction 5.032940 mph.
- `high_speed`: `s3_day2_8mph` window 62 (8 mph), expected prediction 7.831256 mph.

Fixtures come from training data. They verify feature extraction,
serialization, and integration parity—not predictive accuracy.

## Limitations

- Only one Subject 3 collection day is available.
- Data were collected in a controlled treadmill environment.
- No independent Subject 3 test session exists.
- Overlapping windows are not independent samples.
- Training-fit metrics are optimistic.
- Grouped and leave-one-speed-out values are internal diagnostics.
- External live performance remains unknown.

## Live-test policy

Today's new live treadmill recordings are the first external deployment check.
Evaluate and preserve those results before considering any addition to the
training dataset. Do not tune this frozen package using that first live run.
