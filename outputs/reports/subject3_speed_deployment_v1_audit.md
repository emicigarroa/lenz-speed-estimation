# Subject 3 speed deployment v1 audit

## Decision

**Dataset and runtime compatibility audit: PASS.**

The proposed deployment training pool contains only approved Subject 3 Day 2
natural-cadence steady-state windows. No model artifact was serialized.

> **Critical limitation:** Subject 3 has no independent test day or held-out
> validation dataset. The values below are training-fit and internal grouped
> diagnostics only. They are **not an independent validation result** and must
> not be reported as expected live deployment accuracy.

## Proposed artifact identity

- `model_version`: `subject3_speed_deployment_v1`
- `model_role`: `deployment`
- `model_identity`: `Subject 3 calibrated deployment model`
- `subject_scope`: Subject 3 only
- `output_unit`: mph
- `window_sec`: 5.0
- `step_sec`: 2.5
- `fs_hz`: 200
- Proposed estimator: `RandomForestRegressor(n_estimators=200, max_depth=5, random_state=42)`

## Recording inventory

- Subject 3 manifest recordings discovered: 13
- Recordings proposed for deployment training: 13
- Approved windows: 1185
- Unmanifested raw files: None.
- Manifest paths missing from disk: None.

| recording_id | relative_path | speed_mph | approved_trim_start_sec | approved_trim_end_sec | steady_state_end_timestamp_sec | usable_steady_state_duration_sec | included_window_count | observed_fs_hz | boundary_window_check_passed |
|---|---|---|---|---|---|---|---|---|---|
| s3_day2_2mph | data/raw/subject_3_day2/subject3_emi_day2_2min_2.0mph.csv | 2.000 | 26.000 | 5.080 | 185.000 | 159.000 | 62 | 199.995 | True |
| s3_day2_2p5mph | data/raw/subject_3_day2/subject3_emi_day2_2min_2.5mph.csv | 2.500 | 22.000 | 5.750 | 147.005 | 125.005 | 49 | 199.995 | True |
| s3_day2_3mph | data/raw/subject_3_day2/subject3_emi_day2_2min_3.0mph.csv | 3.000 | 19.000 | 5.520 | 193.000 | 174.000 | 68 | 199.995 | True |
| s3_day2_3p5mph | data/raw/subject_3_day2/subject3_emi_day2_2min_3.5mph.csv | 3.500 | 18.000 | 10.280 | 131.000 | 113.000 | 44 | 199.995 | True |
| s3_day2_4mph | data/raw/subject_3_day2/subject3_emi_day2_2min_4.0mph.csv | 4.000 | 27.000 | 10.530 | 132.005 | 105.005 | 41 | 199.995 | True |
| s3_day2_4p5mph | data/raw/subject_3_day2/subject3_emi_day2_5min_4.5mphcsv.csv | 4.500 | 62.000 | 15.150 | 346.000 | 284.000 | 112 | 199.995 | True |
| s3_day2_5mph | data/raw/subject_3_day2/subject3_emi_day2_5min_5.0mph.csv | 5.000 | 25.000 | 16.600 | 331.000 | 306.000 | 121 | 199.995 | True |
| s3_day2_5p5mph | data/raw/subject_3_day2/subject3_emi_day2_5min_5.5mph.csv | 5.500 | 32.000 | 5.270 | 224.000 | 192.000 | 75 | 199.995 | True |
| s3_day2_6mph | data/raw/subject_3_day2/subject3_emi_day2_5min_6.0mph.csv | 6.000 | 44.000 | 14.240 | 344.000 | 300.000 | 119 | 199.995 | True |
| s3_day2_6p5mph | data/raw/subject_3_day2/subject3_emi_day2_5min_6.5mph.csv | 6.500 | 28.000 | 18.490 | 342.000 | 314.000 | 124 | 199.995 | True |
| s3_day2_7mph | data/raw/subject_3_day2/subject3_emi_day2_5min_7.0mph.csv | 7.000 | 5.000 | 17.040 | 314.000 | 309.000 | 122 | 199.995 | True |
| s3_day2_7p5mph | data/raw/subject_3_day2/subject3_emi_day2_5min_7.5mph.csv | 7.500 | 43.000 | 18.400 | 356.000 | 313.000 | 124 | 199.995 | True |
| s3_day2_8mph | data/raw/subject_3_day2/subject3_emi_day2_5min_8.0mph.csv | 8.000 | 57.000 | 16.800 | 371.000 | 314.000 | 124 | 199.995 | True |

### Excluded Subject 3 recordings

No Subject 3 manifest recording was excluded by the proposed policy.

### Windows by speed

| speed_mph | recordings | windows |
|---|---|---|
| 2.000 | 1 | 62 |
| 2.500 | 1 | 49 |
| 3.000 | 1 | 68 |
| 3.500 | 1 | 44 |
| 4.000 | 1 | 41 |
| 4.500 | 1 | 112 |
| 5.000 | 1 | 121 |
| 5.500 | 1 | 75 |
| 6.000 | 1 | 119 |
| 6.500 | 1 | 124 |
| 7.000 | 1 | 122 |
| 7.500 | 1 | 124 |
| 8.000 | 1 | 124 |

## Trim and window safety

- Approved trim fields were selected through the same `_selected_trim_values`
  path used by the dataset builder.
- Every included row has `trim_review_status=approved`.
- Every included row has
  `trim_method=manual_review_of_auto_proposal`.
- Duplicate Subject 3 manifest IDs: 0.
- Duplicate Subject 3 manifest raw paths: 0.
- Duplicate valid-IMU timestamps: 0.
- Exact duplicate valid-IMU raw rows: 0.
- Known filename notes: `s3_day2_4p5mph` retains `data/raw/subject_3_day2/subject3_emi_day2_5min_4.5mphcsv.csv` (new natural-cadence data; raw file values unmodified; auto trim confidence high; quality flags: filename_has_mphcsv_typo; trim diagnostic plot manually inspected and approved)
- Window time is sample-index based at 200 Hz.
- Every window contains exactly 1,000 samples.
- Consecutive windows begin 500 samples apart.
- The first included window begins at the approved steady-state start.
- The final complete window ends no later than the approved steady-state end.
- Partial final windows are dropped.
- Ramp-up, ramp-down, dismount, and stationary sections outside the manually
  approved boundaries do not enter this proposed training pool.

## Feature and runtime compatibility

- Canonical inputs: `ax_g, ay_g, az_g, gx_dps, gy_dps, gz_dps`
- Units: acceleration in g; angular rate in degrees per second.
- Nominal sample rate: 200 Hz.
- Frozen runtime feature extractor:
  `exported_models/subject1_speed_deployment_v1/feature_extractor.py`
- Runtime extractor SHA-256: `20d47e15981c3ca0f7bd783bd40d016254302af27476e79d048b4207d466c895`
- Subject 1 benchmark extractor SHA-256:
  `20d47e15981c3ca0f7bd783bd40d016254302af27476e79d048b4207d466c895`
- Extractors match byte-for-byte: yes.
- Maximum research-versus-runtime feature difference across all Subject 3
  windows: `0.000e+00`
- All 19 feature values are numeric and finite: yes.
- Required estimator input order:

1. `Cadence_spm`
2. `RMS_Z`
3. `PeakToPeak_Z`
4. `Gyro_RMS_X`
5. `Gyro_RMS_Y`
6. `Gyro_RMS_Z`
7. `Accel_Mag_RMS`
8. `Dynamic_Accel_Mag_RMS`
9. `Accel_Mag_P95_P05`
10. `Accel_Mag_Jerk_RMS`
11. `Accel_HighFreq_Energy_Ratio`
12. `Gyro_Mag_RMS`
13. `GyroY_PeakToPeak`
14. `Accel_Anisotropy`
15. `Vertical_Peak_Sharpness`
16. `Impact_Impulse`
17. `Peak_Symmetry`
18. `Impact_Crest_Factor`
19. `Impact_Local_Kurtosis`

## Diagnostic evaluation

All splits keep complete recordings together. No random window split was used.

| evaluation | recordings | windows | MAE | RMSE | R2 | bias_mph |
|---|---|---|---|---|---|---|
| training fit | 13 | 1185 | 0.093064 | 0.147573 | 0.993084 | -0.000191 |
| internal grouped diagnostic (5-fold by recording) | 13 | 1185 | 0.490334 | 0.533579 | 0.909581 | 0.107466 |
| internal grouped diagnostic (leave-one-speed-out) | 13 | 1185 | 0.426883 | 0.473717 | 0.928732 | 0.072360 |

### Error by speed

| speed_mph | recordings | windows | training_fit_MAE | grouped_recording_MAE | leave_one_speed_out_MAE |
|---|---|---|---|---|---|
| 2.000000 | 1 | 62 | 0.000524 | 1.027600 | 0.502016 |
| 2.500000 | 1 | 49 | 0.001327 | 0.530937 | 0.150816 |
| 3.000000 | 1 | 68 | 0.000956 | 0.298970 | 0.130257 |
| 3.500000 | 1 | 44 | 0.000795 | 0.362948 | 0.218578 |
| 4.000000 | 1 | 41 | 0.001639 | 0.465346 | 0.458938 |
| 4.500000 | 1 | 112 | 0.028213 | 0.625112 | 0.637899 |
| 5.000000 | 1 | 121 | 0.044619 | 0.486529 | 0.479690 |
| 5.500000 | 1 | 75 | 0.151750 | 0.512412 | 0.515944 |
| 6.000000 | 1 | 119 | 0.086126 | 0.415471 | 0.345994 |
| 6.500000 | 1 | 124 | 0.146573 | 0.471570 | 0.471019 |
| 7.000000 | 1 | 122 | 0.179374 | 0.453694 | 0.442188 |
| 7.500000 | 1 | 124 | 0.131763 | 0.268405 | 0.273535 |
| 8.000000 | 1 | 124 | 0.188952 | 0.581274 | 0.600175 |

Interpretation:

- `training fit` measures apparent fit on the same windows used for training.
- `internal grouped diagnostic (5-fold by recording)` keeps every recording
  wholly inside one fold.
- `internal grouped diagnostic (leave-one-speed-out)` removes all windows at
  one target speed per fold.
- Neither diagnostic is an independent validation result because all source
  recordings come from the same Subject 3 collection session.

## Proposed golden fixture sources

- `low_speed`: `s3_day2_2mph`, 2 mph, window 31.
- `mid_speed`: `s3_day2_5mph`, 5 mph, window 60.
- `high_speed`: `s3_day2_8mph`, 8 mph, window 62.

Use the middle complete window from each approved recording for eventual
feature-extraction, serialization, and UI integration parity checks. These
fixtures come from the proposed training dataset and therefore are **not
independent accuracy tests**.

## Proposed final artifact contents

When the export is explicitly approved, create a separate
`exported_models/subject3_speed_deployment_v1/` package containing:

- `model.joblib`
- `metadata.json`
- `MODEL_CARD.md`
- `feature_extractor.py` copied byte-for-byte from the frozen Subject 1 runtime
- `inference.py` using the same streaming contract
- `requirements-lock.txt`
- low/mid/high fixture window CSVs
- expected feature JSONs
- expected prediction JSONs

Do not call this a benchmark artifact and do not attach an independently
validated MAE.

## Risks for the first live UI check

- The first live run is the only genuinely external Subject 3 deployment check
  currently available; do not tune the model to that run beforehand.
- Training data are controlled treadmill recordings from one session.
- Outdoor motion, mount movement, glasses repositioning, packet gaps, and
  sampling-rate drift may shift feature distributions.
- A personalized Subject 3 model must not be presented as cross-subject.
- Random Forest predictions cannot extrapolate reliably beyond the trained
  2.0--8.0 mph range.
- Streaming integration must preserve the six canonical columns, units,
  200 Hz nominal rate, 5-second warm-up, and 2.5-second update cadence.

## Reproducibility

- ML commit: `92036ca`
- Environment: Python 3.13.12, NumPy 2.5.0, SciPy 1.18.0, scikit-learn 1.9.0, joblib 1.5.3
- Audit script: `scripts/audit_subject3_speed_deployment_v1.py`
- Inventory: `outputs/tables/subject3_speed_deployment_v1_inventory.csv`
- Diagnostics: `outputs/tables/subject3_speed_deployment_v1_diagnostics.csv`
